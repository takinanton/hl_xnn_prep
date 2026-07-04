""
from __future__ import annotations

import logging
import time
from typing import Optional

from bot.config import Settings
from bot.config import settings as _global_settings
from bot.journal import (
    close_trade,
    insert_rejected,
    insert_trade,
    mark_tp1_partial,
    open_trades,
    update_trade_sl,
    update_trade_sl_order,
    update_trade_tp_order,
)
from bot.liquidity import LiquiditySnapshot, SnapshotHolder
from bot.risk import SizeResult, check_concurrent_cap, check_mm_cap, compute_size

from bot.strategy_xnn import Position, PositionManager, Signal

log = logging.getLogger(__name__)

_ENTRY_ABORT_COOLDOWN: dict = {}
ENTRY_ABORT_COOLDOWN_SEC = 900.0

def _register_entry_abort(coin: str) -> None:
    try:
        _ENTRY_ABORT_COOLDOWN[coin] = time.time() + ENTRY_ABORT_COOLDOWN_SEC
    except Exception:
        pass

def _in_entry_cooldown(coin: str) -> bool:
    until = _ENTRY_ABORT_COOLDOWN.get(coin, 0.0)
    if until and time.time() < until:
        return True
    if until:
        _ENTRY_ABORT_COOLDOWN.pop(coin, None)
    return False

_SL_REPLACE_THRESH = 0.0005

_RESTORE_REANCHOR_PCT = 0.06

def _dry_block(what: str) -> bool:
    ""
    if _global_settings.dry_run:
        log.warning("[DRY-RUN] BLOCKED %s — no order sent", what)
        return True
    return False

def attempt_entry(
    signal: Signal,
    client,
    settings: Settings,
    universe_tiers: dict,
    bar_age_sec: float,
    snapshot_holder: SnapshotHolder,
) -> Optional[Position]:
    ""

    if _dry_block(f"attempt_entry({signal.coin} {signal.tf} {signal.side})"):
        return None

    bar_age_gate = settings.bar_age_gate_for(signal.tf)
    if bar_age_sec > bar_age_gate:
        reason = f"stale_signal: bar_age={bar_age_sec:.0f}s > {bar_age_gate}s (tf={signal.tf})"
        log.info("REJECT %s %s %s: %s", signal.coin, signal.tf, signal.side, reason)
        insert_rejected(
            coin=signal.coin, tf=signal.tf,
            trigger_price=signal.trigger_price,
            entry_price=signal.entry_price,
            sl_price=signal.sl_price,
            reason=reason,
            direction=signal.side,
        )
        return None

    tier = universe_tiers.get(signal.coin, 2)
    if tier not in (1, 2):
        reason = f"tier_excluded: TIER {tier}"
        _reject_and_log(signal, reason)
        return None

    try:
        equity = client.account_value()
    except Exception as e:
        log.error("account_value() failed: %s — skipping entry", e)
        return None

    if equity <= 0:
        _reject_and_log(signal, "equity_zero_or_negative")
        return None

    try:
        open_positions_exchange = client.open_positions()
        n_open = len(open_positions_exchange)
    except Exception as e:
        log.error("open_positions() failed: %s — skipping entry", e)
        return None

    allowed, reason = check_concurrent_cap(n_open, settings.max_concurrent)
    if not allowed:
        _reject_and_log(signal, reason)
        return None

    try:
        meta = client.asset(signal.coin)
    except KeyError:
        _reject_and_log(signal, f"asset_not_found: {signal.coin}")
        return None

    _meta_max_lev = int(getattr(meta, "max_leverage", 0) or 0)
    eff_lev = min(settings.leverage, _meta_max_lev) if _meta_max_lev > 0 else settings.leverage
    if eff_lev < settings.leverage:
        log.info("%s: asset max_leverage=%dx < LEVERAGE=%dx — using %dx",
                 signal.coin, _meta_max_lev, settings.leverage, eff_lev)

    size_result = compute_size(
        entry_price=signal.entry_price,
        sl_price=signal.sl_price,
        account_value=equity,
        settings=settings,
        sz_decimals=meta.sz_decimals,
        leverage_eff=eff_lev,
    )
    if size_result is None:
        _reject_and_log(signal, "size_compute_failed: risk too small for min_size")
        return None

    target_notional = size_result.notional

    snapshot = snapshot_holder.current()
    liq_profile = snapshot.get(signal.coin) if snapshot is not None else None
    if liq_profile is None:

        from bot import liquidity_snapshot as _liq_snap_mod
        from bot.liquidity_snapshot import fetch_one
        liq_profile = snapshot_holder.fetch_inline(
            signal.coin, lambda: fetch_one(client, signal.coin),
        )
        if liq_profile is None:

            reason = getattr(_liq_snap_mod, "last_fetch_one_reject_reason", None) \
                or "liq_inline_fetch_failed"
            log.warning(
                "%s missing from snapshot and inline fetch failed — rejecting (%s)",
                signal.coin, reason,
            )
            _reject_and_log(signal, reason)
            return None
        log.info("%s patched into snapshot via inline fetch", signal.coin)

    liq_cap_notional = settings.liq_size_cap_pct * liq_profile.avg_1h_vol_usd
    final_notional = min(target_notional, liq_cap_notional)

    if final_notional < settings.liq_min_trade_usd:
        reason = (
            f"liq_below_min_trade: cap=${liq_cap_notional:.2f} < "
            f"min=${settings.liq_min_trade_usd:.2f} (1h_vol=${liq_profile.avg_1h_vol_usd:.0f})"
        )
        log.info("REJECT %s %s: %s", signal.coin, signal.tf, reason)
        _reject_and_log(signal, reason)
        return None

    if final_notional < target_notional:
        pct = 100.0 * final_notional / target_notional if target_notional > 0 else 0.0
        log.info(
            "%s liq-capped to %.1f%% of target ($%.0f/$%.0f, 1h_vol=$%.0f)",
            signal.coin, pct, final_notional, target_notional, liq_profile.avg_1h_vol_usd,
        )
        size_result = compute_size(
            entry_price=signal.entry_price,
            sl_price=signal.sl_price,
            account_value=equity,
            settings=settings,
            sz_decimals=meta.sz_decimals,
            liquidity_cap_notional=final_notional,
            leverage_eff=eff_lev,
        )
        if size_result is None:
            _reject_and_log(signal, "size_after_liq_cap_zero")
            return None

    if size_result.size < meta.min_size:
        reason = (
            f"below_min_size: size={size_result.size} < "
            f"extended_min={meta.min_size} for {signal.coin}"
        )
        _reject_and_log(signal, reason)
        return None

    try:
        existing_margin_usd = client.margin_used_usd()
    except Exception as e:
        if open_positions_exchange:
            log.warning(
                "MM-cap fail-closed: margin_used_usd() failed with %d open position(s); "
                "refusing entry for %s: %s",
                len(open_positions_exchange), signal.coin, e,
            )
            _reject_and_log(signal, f"mm_cap_margin_read_failed: {e}")
            return None

        log.warning("margin_used_usd() failed but no open positions; treating existing margin as $0: %s", e)
        existing_margin_usd = 0.0
    mm_allowed, mm_reason = check_mm_cap(
        new_notional=size_result.notional,
        eff_lev=eff_lev,
        existing_margin_usd=existing_margin_usd,
        account_value=equity,
        mm_cap_pct=settings.mm_cap_pct,
    )
    if not mm_allowed:
        _reject_and_log(signal, mm_reason)
        return None

    if hasattr(client, "update_leverage"):
        _lev_resp = client.update_leverage(signal.coin, eff_lev)
        _lev_ok = _lev_resp is not None and (
            not isinstance(_lev_resp, dict) or _lev_resp.get("status") in (None, "ok")
        )
        if not _lev_ok:
            _reject_and_log(signal, f"leverage_set_failed: {eff_lev}x resp={_lev_resp}")
            return None

    _cap = settings.entry_limit_cap_pct
    if signal.side == "long":
        limit_px = signal.entry_price * (1 + _cap)
    else:
        limit_px = signal.entry_price * (1 - _cap)
    limit_px = client.round_price(signal.coin, limit_px)

    log.info(
        "ENTRY %s %s: trigger=%.6f entry=%.6f limit=%.6f sl=%.6f tp1=%.6f size=%s",
        signal.coin, signal.tf,
        signal.trigger_price, signal.entry_price, limit_px,
        signal.sl_price, signal.tp1_price, size_result.size,
    )

    is_long = (signal.side == "long")

    try:
        _mark_now = client.mark_price(signal.coin)
    except Exception:
        _mark_now = 0.0
    if _mark_now and _mark_now > 0 and (
        (is_long and _mark_now > limit_px)
        or ((not is_long) and _mark_now < limit_px)
    ):
        log.info(
            "PRICE-GATE skip %s %s: mark %.6f past cap-limit %.6f (%s) — not chasing",
            signal.coin, signal.tf, _mark_now, limit_px, signal.side,
        )
        insert_rejected(
            coin=signal.coin, tf=signal.tf,
            trigger_price=signal.trigger_price,
            entry_price=signal.entry_price,
            sl_price=signal.sl_price,
            reason=f"price_gate_skip: mark {_mark_now:.6f} past cap-limit {limit_px:.6f} ({signal.side})",
            direction=signal.side,
        )
        return None
    fill_result = _place_and_wait_fill(
        client=client,
        coin=signal.coin,
        is_buy=is_long,
        size=size_result.size,
        limit_px=limit_px,
        trigger_px=signal.entry_price,
        ttl_sec=settings.entry_limit_ttl_sec,
        min_fill_ratio=settings.min_fill_ratio,
        meta=meta,
    )

    if fill_result is None:
        insert_rejected(
            coin=signal.coin, tf=signal.tf,
            trigger_price=signal.trigger_price,
            entry_price=signal.entry_price,
            sl_price=signal.sl_price,
            reason="entry_limit_unfilled: TTL expired or emergency close",
            direction=signal.side,
        )
        return None

    actual_entry, filled_size = fill_result

    client.invalidate_positions_cache()

    _slip = ((actual_entry - signal.entry_price) / signal.entry_price) if is_long \
        else ((signal.entry_price - actual_entry) / signal.entry_price)

    sl_to_place, _liq_action = ensure_sl_inside_liq(
        client=client, coin=signal.coin, side=signal.side,
        sl_px=signal.sl_price, size=filled_size,
    )
    if _liq_action not in ("no_position", "cross_account_safe", "already_safe", "dry_skip"):
        log.warning("SL liq-guard %s %s: action=%s sl %.6f→%.6f",
                    signal.coin, signal.tf, _liq_action, signal.sl_price, sl_to_place)

    sl_order_id = _place_sl_with_retry(
        client=client,
        coin=signal.coin,
        size=filled_size,
        sl_price=sl_to_place,
        side=signal.side,
    )

    if sl_order_id is not None and not _sl_inside_liq_ok(client, signal.coin, signal.side, sl_to_place):
        log.critical(
            "INVARIANT FAIL %s %s: SL %.6f still OUTSIDE liquidation after guard — "
            "emergency closing rather than hold an unprotected position",
            signal.coin, signal.tf, sl_to_place,
        )
        try:
            client.cancel_sl_order(signal.coin, sl_order_id)
        except Exception as e:
            log.warning("cancel SL after invariant-fail %s: %s", signal.coin, e)
        _ensure_flat(client, signal.coin, is_buy_open=is_long)
        insert_rejected(
            coin=signal.coin, tf=signal.tf,
            trigger_price=signal.trigger_price,
            entry_price=signal.entry_price,
            sl_price=signal.sl_price,
            reason=f"sl_outside_liquidation_invariant_fail (action={_liq_action})",
            direction=signal.side,
        )
        return None
    if sl_order_id is None:
        log.error(
            "SL placement FAILED 3x for %s %s — emergency closing naked position",
            signal.coin, signal.tf,
        )

        if not _ensure_flat(client, signal.coin, is_buy_open=is_long):
            log.critical(
                "EMERGENCY CLOSE/PROTECT FAILED for %s — MANUAL INTERVENTION REQUIRED",
                signal.coin,
            )
        insert_rejected(
            coin=signal.coin, tf=signal.tf,
            trigger_price=signal.trigger_price,
            entry_price=signal.entry_price,
            sl_price=signal.sl_price,
            reason="sl_placement_failed_3x_naked_position_closed",
            direction=signal.side,
        )
        return None

    trade_id = insert_trade(
        coin=signal.coin,
        tf=signal.tf,
        entry=actual_entry,
        entry_intended=signal.entry_price,
        sl_initial=signal.sl_price,
        tp1=signal.tp1_price,
        size=filled_size,
        risk_dollars=size_result.risk_dollars,
        notional=filled_size * actual_entry,
        walk_slip_pct=_slip,
        entry_order_id=None,
        notes=(
            f"f1_dist={signal.f1_dist:.2f} pivot_h={signal.pivot_high:.6f} "
            f"pivot_l={signal.pivot_low:.6f} liq_1h_vol=${liq_profile.avg_1h_vol_usd:.0f}"
        ),
        direction=signal.side,
    )
    if sl_order_id:
        update_trade_sl_order(trade_id, sl_order_id)

    pos = Position(
        coin=signal.coin,
        tf=signal.tf,
        entry_price=actual_entry,
        sl_initial=signal.sl_price,
        sl_current=sl_to_place,
        tp1_price=signal.tp1_price,
        size=filled_size,
        bar_entry_idx=0,
        side=signal.side,
    )
    pos.__dict__["_trade_id"] = trade_id
    pos.__dict__["_sl_order_id"] = sl_order_id
    pos.__dict__["_orig_size"] = filled_size
    pos.__dict__["_sl_placed_px"] = sl_to_place

    tp_oid = None
    tp_frac = getattr(settings, "tp1_partial_frac", 0.0)
    if tp_frac > 0:
        tp_size = filled_size * tp_frac
        try:
            tp_resp = client.limit_reduce_only(
                coin=signal.coin,
                is_buy=(signal.side == "short"),
                sz=tp_size,
                limit_px=signal.tp1_price,
            )
            if tp_resp.get("status") == "ok":
                sts = tp_resp["response"]["data"]["statuses"]
                if sts and "resting" in sts[0]:
                    tp_oid = sts[0]["resting"].get("oid")
            log.info("Partial TP %s %s: %.4f @ %.6f (50%% maker, oid=%s)",
                     signal.coin, signal.tf, tp_size, signal.tp1_price, tp_oid)
        except Exception as e:
            log.warning("Partial TP limit place failed for %s (non-fatal): %s", signal.coin, e)
    pos.__dict__["_tp_oid"] = tp_oid
    if tp_oid and trade_id:
        update_trade_tp_order(trade_id, tp_oid)

    return pos

def ensure_sl_inside_liq(client, coin: str, side: str, sl_px: float, size: float):
    ""
    buf = getattr(_global_settings, "liq_sl_buffer_pct", 0.02)
    is_long = (side == "long")

    def _inside(sl: float, liq: float) -> bool:
        if liq is None or liq <= 0:
            return True
        return (sl > liq * (1.0 + buf)) if is_long else (sl < liq * (1.0 - buf))

    def _target_sl_edge(liq: float) -> float:

        return liq * (1.0 + buf) if is_long else liq * (1.0 - buf)

    if _dry_block(f"ensure_sl_inside_liq({coin} {side} sl={sl_px})"):
        return sl_px, "dry_skip"

    liq_info = None
    if hasattr(client, "position_liquidation"):
        try:
            liq_info = client.position_liquidation(coin)
        except Exception as e:
            log.warning("ensure_sl_inside_liq: position_liquidation(%s) threw: %s", coin, e)
            liq_info = None
    if liq_info is None:

        return sl_px, "no_position"

    liq_px = liq_info.get("liq_px")
    margin_mode = str(liq_info.get("margin_mode", "cross")).lower()

    if liq_px is None or liq_px <= 0:
        return sl_px, "cross_account_safe"

    if _inside(sl_px, liq_px):
        return sl_px, "already_safe"

    action_parts = []

    if margin_mode == "isolated" and hasattr(client, "add_isolated_margin"):
        for it in range(3):

            need_px = _target_sl_edge(liq_px)
            delta_px = abs(need_px - liq_px)

            add_usd = max(1.0, size * delta_px * 1.25)
            log.warning(
                "ensure_sl_inside_liq REMEDY-A %s %s iter=%d: liqPx=%.6f vs SL=%.6f "
                "(buf=%.4f) → add isolated margin $%.2f",
                coin, side, it + 1, liq_px, sl_px, buf, add_usd,
            )
            resp = client.add_isolated_margin(coin, add_usd)
            if resp is None:
                log.warning("ensure_sl_inside_liq REMEDY-A %s: add_isolated_margin failed "
                            "→ falling back to REMEDY-B clamp", coin)
                break
            action_parts.append("add_margin")

            try:
                liq_info = client.position_liquidation(coin, fresh=True)
            except TypeError:

                liq_info = client.position_liquidation(coin)
            except Exception:
                liq_info = None
            if not liq_info:
                break
            new_liq = liq_info.get("liq_px")
            if new_liq is None or new_liq <= 0:

                return sl_px, "+".join(action_parts) or "cross_account_safe"
            liq_px = new_liq
            if _inside(sl_px, liq_px):
                log.info("ensure_sl_inside_liq REMEDY-A %s: SL %.6f now inside liqPx %.6f "
                         "(buf=%.4f) after %d top-up(s)", coin, sl_px, liq_px, buf, it + 1)
                return sl_px, "+".join(action_parts)

    edge = _target_sl_edge(liq_px)
    new_sl = max(sl_px, edge) if is_long else min(sl_px, edge)
    try:
        new_sl = client.round_price(coin, new_sl)
    except Exception:
        pass

    if not _inside(new_sl, liq_px):
        bump = liq_px * buf * 0.5
        new_sl = (new_sl + bump) if is_long else (new_sl - bump)
        try:
            new_sl = client.round_price(coin, new_sl)
        except Exception:
            pass
    action_parts.append("clamp")
    log.warning(
        "ensure_sl_inside_liq REMEDY-B CLAMP %s %s: liqPx=%.6f buf=%.4f "
        "old_sl=%.6f → new_sl=%.6f (SL was OUTSIDE liquidation)",
        coin, side, liq_px, buf, sl_px, new_sl,
    )
    return new_sl, "+".join(action_parts)

def _sl_inside_liq_ok(client, coin: str, side: str, sl_px: float) -> bool:
    ""
    if _global_settings.dry_run:
        return True
    buf = getattr(_global_settings, "liq_sl_buffer_pct", 0.02)
    if not hasattr(client, "position_liquidation"):
        return True
    try:
        info = client.position_liquidation(coin)
    except Exception:
        return True
    if not info:
        return True
    liq = info.get("liq_px")
    if liq is None or liq <= 0:
        return True
    return (sl_px > liq * (1.0 + buf)) if side == "long" else (sl_px < liq * (1.0 - buf))

def _place_sl_with_retry(
    client,
    coin: str,
    size: float,
    sl_price: float,
    attempts: int = 3,
    side: str = "long",
) -> Optional[int]:
    ""
    if _dry_block(f"trigger_sl({coin} sz={size} px={sl_price})"):
        return None
    is_buy_to_close = (side == "short")
    for attempt in range(attempts):
        try:
            resp = client.trigger_sl(coin=coin, is_buy=is_buy_to_close, sz=size, trigger_px=sl_price)
        except Exception as e:
            log.warning("SL placement attempt %d/%d exception for %s: %s",
                        attempt + 1, attempts, coin, e)
            time.sleep(0.5 * (attempt + 1))
            continue
        if resp.get("status") == "ok":
            try:
                statuses = resp["response"]["data"]["statuses"]
                if statuses and "resting" in statuses[0]:
                    return statuses[0]["resting"].get("oid")
            except Exception:
                pass
        log.warning("SL placement attempt %d/%d failed for %s: %s",
                    attempt + 1, attempts, coin, resp)
        time.sleep(0.5 * (attempt + 1))
    return None

def _sl_confirmed_live(client, coin: str, sl_order_id) -> bool:
    ""
    if not sl_order_id:
        return False
    try:
        live = client.list_open_sl_orders(coin)
    except Exception as e:
        log.warning("SL-liveness list threw for %s: %s — assuming live (stored oid=%s)",
                    coin, e, sl_order_id)
        return True
    try:
        return any(str(o) == str(sl_order_id) for o in (live or []))
    except Exception:
        return False

def _confirm_sl_live_poll(client, coin: str, sl_order_id, attempts: int = 4) -> bool:
    ""
    for i in range(attempts):
        if _sl_confirmed_live(client, coin, sl_order_id):
            return True
        time.sleep(0.75 * (i + 1))
    return False

def _ensure_flat(client, coin: str, is_buy_open: bool, known_filled_sz: float = 0.0) -> bool:
    ""
    if _dry_block(f"_ensure_flat({coin})"):
        return True
    if known_filled_sz and known_filled_sz > 0:

        for _ in range(6):
            try:
                client.invalidate_positions_cache()
                _p = client.open_positions().get(coin)
            except Exception:
                _p = None
            if _p:
                break
            time.sleep(1.0)
    for _ in range(3):
        try:
            client.invalidate_positions_cache()
            pos = client.open_positions().get(coin)
        except Exception:
            pos = "?"
        if pos is None:
            return True
        client.market_close(coin)
        time.sleep(1.0)
    try:
        client.invalidate_positions_cache()
        pos = client.open_positions().get(coin)
    except Exception:
        pos = None
    if not pos:
        return True
    try:
        sz = abs(float(pos.get("szi", 0)))
        mark = client.mark_price(coin)
        if sz > 0 and mark > 0:
            trig = mark * 0.975 if is_buy_open else mark * 1.025
            client.trigger_sl(coin=coin, is_buy=(not is_buy_open), sz=sz, trigger_px=trig)
            log.error("ABORTED ENTRY %s left residual %.6f after 3x market_close - placed protective SL @ ~%.4f", coin, sz, trig)
    except Exception as e:
        log.error("ABORTED ENTRY %s: FAILED to place protective SL on residual: %s", coin, e)
    return False

def _place_and_wait_fill(
    client,
    coin: str,
    is_buy: bool,
    size: float,
    limit_px: float,
    ttl_sec: int,
    min_fill_ratio: float,
    meta,
    trigger_px: float = 0.0,
) -> Optional[tuple[float, float]]:
    ""

    if _in_entry_cooldown(coin):
        log.info("Entry cooldown active for %s — skipping (recent post-fill abort)", coin)
        return None

    if trigger_px and trigger_px > 0:
        _sc_deadline = time.time() + max(1, int(ttl_sec))
        while True:
            try:
                _mk = client.mark_price(coin)
            except Exception:
                _mk = 0.0
            if _mk and _mk > 0:
                if is_buy:
                    if _mk > limit_px:
                        log.info("STOP-entry skip %s: mark %.6f past cap-limit %.6f (long) - not chasing", coin, _mk, limit_px)
                        return None
                    if _mk >= trigger_px:
                        break
                else:
                    if _mk < limit_px:
                        log.info("STOP-entry skip %s: mark %.6f past cap-limit %.6f (short) - not chasing", coin, _mk, limit_px)
                        return None
                    if _mk <= trigger_px:
                        break
            if time.time() >= _sc_deadline:
                log.info("STOP-entry skip %s: price never reclaimed trigger %.6f within %ss (mark=%.6f, %s)", coin, trigger_px, ttl_sec, _mk, "buy" if is_buy else "sell")
                return None
            time.sleep(1.5)

    t_start = time.time()
    try:
        resp = client.market_open(coin=coin, is_buy=is_buy, sz=size)
    except Exception as e:
        log.error("market_open(%s) exception: %s", coin, e)
        return None

    try:
        statuses = resp["response"]["data"]["statuses"]
        s = statuses[0] if statuses else {}
        if "error" in s:
            log.warning("market_open(%s) error: %s", coin, s["error"])
            return None
        if "filled" in s:
            avg_px_str = s["filled"].get("avgPx", "0")
            avg_px = float(avg_px_str) if avg_px_str else 0.0
            total_sz_str = s["filled"].get("totalSz", "0")
            filled_sz = float(total_sz_str) if total_sz_str else size

            _breach = (avg_px > limit_px * 1.001) if is_buy else (avg_px < limit_px * 0.999)
            if avg_px > 0 and _breach:
                log.warning(
                    "Fill price %.6f exceeds limit_px %.6f (cap breach) — treating as rejected",
                    avg_px, limit_px,
                )
                _register_entry_abort(coin)
                _ensure_flat(client, coin, is_buy, known_filled_sz=filled_sz)
                return None

            fill_ratio = filled_sz / size if size > 0 else 0
            if fill_ratio < min_fill_ratio:
                log.warning(
                    "Partial fill %s: filled %.4f / %.4f (%.1f%% < %.0f%%) — emergency close",
                    coin, filled_sz, size, fill_ratio * 100, min_fill_ratio * 100,
                )
                _register_entry_abort(coin)
                _ensure_flat(client, coin, is_buy, known_filled_sz=filled_sz)
                return None

            actual_px = avg_px if avg_px > 0 else limit_px
            return actual_px, filled_sz
    except Exception as e:
        log.warning("Fill parse error for %s: %s", coin, e)

    _confirmed_sz = 0.0
    for _ in range(4):
        try:
            client.invalidate_positions_cache()
            _p = client.open_positions().get(coin)
        except Exception as _e2:
            log.warning("open_positions() confirm failed for %s: %s", coin, _e2)
            _p = None
        if _p:
            _confirmed_sz = abs(float(_p.get("szi", 0) or 0))
            if _confirmed_sz > 0:
                break
        time.sleep(1.0)
    if _confirmed_sz > 0:
        mark = client.mark_price(coin)
        if mark > 0:
            log.info(
                "Fill CONFIRMED via open_positions for %s: szi=%.6f @~%.6f (order response was unparseable)",
                coin, _confirmed_sz, mark,
            )
            return mark, _confirmed_sz
    log.warning(
        "No confirmed position for %s after unparseable response — treating as UNFILLED (phantom-fill avoided)",
        coin,
    )
    return None

def _reconcile_restored_sl(client, pos: Position, trade_id, settings: Settings) -> bool:
    ""
    coin = pos.coin
    side = getattr(pos, "side", "long")
    stored_oid = pos.__dict__.get("_sl_order_id")
    try:
        mark = client.mark_price(coin) or 0.0
    except Exception as e:
        log.warning("restore-reconcile %s: mark fetch threw: %s", coin, e)
        mark = 0.0
    if mark <= 0:
        log.warning("restore-reconcile %s: no mark yet — deferring (position untouched)", coin)
        return False

    through = (side == "long" and pos.sl_current >= mark) or \
              (side == "short" and pos.sl_current <= mark)

    if not through and _sl_confirmed_live(client, coin, stored_oid):
        log.info("restore-reconcile %s %s: SL %.6f confirmed live (mark=%.6f) — OK",
                 coin, pos.tf, pos.sl_current, mark)
        return True

    if through:
        new_sl = mark * (1.0 - _RESTORE_REANCHOR_PCT) if side == "long" \
            else mark * (1.0 + _RESTORE_REANCHOR_PCT)
        log.warning(
            "restore-reconcile %s %s (%s): DB SL %.6f is THROUGH mark %.6f (stale row) "
            "— re-anchoring to %.6f, NOT closing", coin, pos.tf, side,
            pos.sl_current, mark, new_sl,
        )
    else:
        new_sl = pos.sl_current
        log.warning("restore-reconcile %s %s (%s): SL not confirmed live — re-placing at %.6f",
                    coin, pos.tf, side, new_sl)

    new_oid = _place_sl_with_retry(client, coin, pos.size, new_sl, side=side)
    if new_oid and _confirm_sl_live_poll(client, coin, new_oid):
        if stored_oid and str(stored_oid) != str(new_oid):
            try:
                client.cancel_sl_order(coin, stored_oid)
            except Exception:
                pass
        pos.sl_current = new_sl
        pos.__dict__["_sl_order_id"] = new_oid
        pos.__dict__["_sl_placed_px"] = new_sl
        if trade_id:
            update_trade_sl(trade_id, new_sl)
            update_trade_sl_order(trade_id, new_oid)
        log.warning("restore-reconcile %s %s: protected at SL=%.6f oid=%s (NOT closed)",
                    coin, pos.tf, new_sl, new_oid)
        return True

    log.error("restore-reconcile %s: protective SL placement FAILED — will retry next tick", coin)
    return False

def manage_open_position(
    pos: Position,
    client,
    settings: Settings,
    position_manager: PositionManager,
    df_latest: dict,
) -> Optional[str]:
    ""

    if _dry_block(f"manage_open_position({pos.coin} {pos.tf})"):
        return None
    trade_id = pos.__dict__.get("_trade_id")
    sl_order_id = pos.__dict__.get("_sl_order_id")

    if pos.__dict__.get("_restore_grace"):
        if _reconcile_restored_sl(client, pos, trade_id, settings):
            pos.__dict__.pop("_restore_grace", None)
            sl_order_id = pos.__dict__.get("_sl_order_id")
        else:
            return None

    tf = pos.tf
    df = df_latest.get(tf)
    if df is None or df.empty:
        return None

    if not _sl_confirmed_live(client, pos.coin, sl_order_id):

        heal_size = pos.size
        try:
            _ex = client.open_positions().get(pos.coin) or client.open_positions().get(f"{pos.coin}-USD")
            if _ex is not None:
                _live_sz = abs(float(_ex.get("szi", 0) or 0))
                if _live_sz > 0:
                    heal_size = _live_sz
        except Exception:
            pass

        _heal_side = getattr(pos, "side", "long")
        heal_sl, _heal_action = ensure_sl_inside_liq(
            client=client, coin=pos.coin, side=_heal_side,
            sl_px=pos.sl_current, size=heal_size,
        )
        log.warning(
            "Position %s %s (%s) has NO confirmed-live SL (stored oid=%s) — re-placing sz=%s at sl=%.6f (liq-guard=%s)",
            pos.coin, pos.tf, _heal_side, sl_order_id, heal_size, heal_sl, _heal_action,
        )
        sl_order_id = _place_sl_with_retry(
            client=client,
            coin=pos.coin,
            size=heal_size,
            sl_price=heal_sl,
            side=_heal_side,
        )

        if sl_order_id is None or not _confirm_sl_live_poll(client, pos.coin, sl_order_id):
            log.error(
                "Position %s %s NAKED — SL re-place/confirm FAILED — emergency closing",
                pos.coin, pos.tf,
            )
            exit_px = client.mark_price(pos.coin) or pos.sl_current
            _emergency_close(client, pos, exit_px, "sl_replace_failed_naked", trade_id, sl_order_id)
            return "sl_replace_failed_naked"
        pos.__dict__["_sl_order_id"] = sl_order_id
        pos.__dict__["_sl_placed_px"] = heal_sl
        pos.sl_current = heal_sl
        if trade_id:
            update_trade_sl_order(trade_id, sl_order_id)
        log.info("Healed NAKED %s %s — SL oid=%s confirmed live on exchange", pos.coin, pos.tf, sl_order_id)

    try:
        exchange_positions = client.open_positions()
        if pos.coin not in exchange_positions and f"{pos.coin}-USD" not in exchange_positions:

            _gone_now = time.time()
            _fg = pos.__dict__.get("_first_gone_ts")
            if _fg is None:
                pos.__dict__["_first_gone_ts"] = _gone_now
                log.info("phantom-guard: %s gone from open_positions -- defer to confirm", pos.coin)
                return None
            if _gone_now - _fg < 90.0:
                return None

            _cancel_tp_limit(client, pos)
            exit_px = client.mark_price(pos.coin) or pos.sl_current
            _record_close(
                trade_id=trade_id, pos=pos, exit_price=exit_px,
                exit_reason="closed_by_exchange",
            )
            return "closed_by_exchange"
        pos.__dict__.pop("_first_gone_ts", None)

        _detect_partial_fill(pos, exchange_positions, position_manager)
    except Exception as e:
        log.warning("open_positions() check failed for %s: %s", pos.coin, e)

    sl_hit = position_manager.check_sl_hit(pos, df, settings.vstop_wick_check)
    if sl_hit is not None:
        exit_px, reason = sl_hit
        log.info("SL hit %s %s: reason=%s exit=%.6f", pos.coin, tf, reason, exit_px)
        _emergency_close(client, pos, exit_px, reason, trade_id, sl_order_id)
        return reason

    new_sl, exit_reason = position_manager.update_sl_on_new_bar(
        pos=pos,
        df=df,
        enable_trail_after_tp=settings.enable_trail_after_tp,
    )

    if exit_reason == "max_run_cap":
        sl_dist_abs = abs(pos.entry_price - pos.sl_initial)
        if getattr(pos, "side", "long") == "long":
            exit_px = pos.entry_price + settings.max_run_r * sl_dist_abs
        else:
            exit_px = pos.entry_price - settings.max_run_r * sl_dist_abs
        _emergency_close(client, pos, exit_px, "max_run_cap", trade_id, sl_order_id)
        return "max_run_cap"

    _trail_side = getattr(pos, "side", "long")

    target_sl, _trail_action = ensure_sl_inside_liq(
        client=client, coin=pos.coin, side=_trail_side,
        sl_px=pos.sl_current, size=pos.size,
    )
    placed_sl = pos.__dict__.get("_sl_placed_px")
    moved = placed_sl is None or abs(target_sl - placed_sl) / max(placed_sl, 1e-9) > _SL_REPLACE_THRESH
    if moved:
        if _trail_action not in ("no_position", "cross_account_safe", "already_safe", "dry_skip"):
            log.warning("SL trail liq-guard %s %s: action=%s sl_current=%.6f → place=%.6f",
                        pos.coin, tf, _trail_action, pos.sl_current, target_sl)

        new_sl_oid = _place_sl_with_retry(
            client=client, coin=pos.coin, size=pos.size,
            sl_price=target_sl, side=_trail_side,
        )
        if new_sl_oid is not None:

            if not _sl_inside_liq_ok(client, pos.coin, _trail_side, target_sl):
                log.critical(
                    "INVARIANT FAIL (trail) %s %s: SL %.6f OUTSIDE liquidation after guard — emergency closing",
                    pos.coin, tf, target_sl,
                )
                try:
                    client.cancel_sl_order(pos.coin, new_sl_oid)
                except Exception as e:
                    log.warning("cancel SL after trail invariant-fail %s: %s", pos.coin, e)
                exit_px = client.mark_price(pos.coin) or target_sl
                _emergency_close(client, pos, exit_px, "sl_outside_liquidation_trail", trade_id, sl_order_id)
                return "sl_outside_liquidation_trail"
            if sl_order_id and sl_order_id != new_sl_oid:
                try:
                    client.cancel_sl_order(pos.coin, sl_order_id)
                except Exception as e:
                    log.warning("cancel old SL %s failed (harmless, reduce-only): %s", pos.coin, e)
            pos.__dict__["_sl_order_id"] = new_sl_oid
            pos.__dict__["_sl_placed_px"] = target_sl
            pos.sl_current = target_sl
            if trade_id:
                update_trade_sl(trade_id, target_sl)
                update_trade_sl_order(trade_id, new_sl_oid)
            log.info("SL re-placed %s %s (%s): → %.6f sz=%.4f oid=%s",
                     pos.coin, tf, _trail_side, target_sl, pos.size, new_sl_oid)
        else:
            log.warning("SL re-place FAILED %s %s — keeping existing SL (not naked)", pos.coin, tf)

    return None

def _emergency_close(client, pos: Position, exit_px: float, reason: str, trade_id, sl_order_id) -> None:
    ""
    if _dry_block(f"_emergency_close({pos.coin} reason={reason})"):
        return
    log.info("EMERGENCY CLOSE %s %s: reason=%s exit=%.6f", pos.coin, pos.tf, reason, exit_px)

    _cancel_tp_limit(client, pos)

    flat = _ensure_flat(client, pos.coin, is_buy_open=(getattr(pos, "side", "long") == "long"))

    if sl_order_id:
        try:
            client.cancel_sl_order(pos.coin, sl_order_id)
        except Exception as e:
            log.warning("cancel_sl_order failed: %s", e)

    if flat:
        _record_close(trade_id, pos, exit_px, reason)
    else:
        log.critical(
            "EMERGENCY CLOSE %s left residual after retries — protective SL placed; "
            "trade kept DB-open for restart recovery", pos.coin,
        )

def _detect_partial_fill(pos: Position, exchange_positions: dict, position_manager) -> None:
    ""
    if getattr(pos, "tp1_partial_done", False):
        return
    orig = pos.__dict__.get("_orig_size", pos.size)
    data = exchange_positions.get(pos.coin) or exchange_positions.get(f"{pos.coin}-USD")
    if not data or orig <= 0:
        return
    try:
        cur_size = abs(float(data.get("szi", 0) or 0))
    except Exception:
        return
    if cur_size <= 0 or cur_size >= orig * 0.9:
        return
    pos.tp1_partial_done = True
    pos.size = cur_size
    be = position_manager.apply_partial_be(pos)
    pos.__dict__["_tp_oid"] = None
    log.info("PARTIAL TP filled %s %s (%s): size %.4f→%.4f, SL→BE=%.6f",
             pos.coin, pos.tf, getattr(pos, "side", "long"), orig, cur_size,
             be if be is not None else pos.sl_current)
    tid = pos.__dict__.get("_trade_id")
    if tid:
        mark_tp1_partial(tid, pos.tp1_price, cur_size,
                         be if be is not None else pos.sl_current)

def _cancel_tp_limit(client, pos: Position) -> None:
    ""
    tp_oid = pos.__dict__.get("_tp_oid")
    if tp_oid:
        try:
            client.cancel_sl_order(pos.coin, tp_oid)
        except Exception as e:
            log.warning("cancel partial-TP limit %s failed (harmless): %s", pos.coin, e)
        pos.__dict__["_tp_oid"] = None

def _record_close(trade_id, pos: Position, exit_price: float, exit_reason: str) -> None:
    if trade_id is None:
        return
    if getattr(pos, "side", "long") == "long":
        pnl = (exit_price - pos.entry_price) * pos.size
        sl_dist = pos.entry_price - pos.sl_initial
        realized_r = (exit_price - pos.entry_price) / sl_dist if sl_dist > 0 else 0.0
    else:
        pnl = (pos.entry_price - exit_price) * pos.size
        sl_dist = pos.sl_initial - pos.entry_price
        realized_r = (pos.entry_price - exit_price) / sl_dist if sl_dist > 0 else 0.0
    close_trade(
        trade_id=trade_id,
        exit_price=exit_price,
        exit_reason=exit_reason,
        pnl_dollars=pnl,
        realized_r=realized_r,
    )

def _reject_and_log(signal: Signal, reason: str) -> None:
    log.info("REJECT %s %s %s: %s", signal.coin, signal.tf, signal.side, reason)
    insert_rejected(
        coin=signal.coin, tf=signal.tf,
        trigger_price=signal.trigger_price,
        entry_price=signal.entry_price,
        sl_price=signal.sl_price,
        reason=reason,
        direction=signal.side,
    )
