""
from __future__ import annotations

import logging
import os
import time
from typing import Dict, Optional

import pandas as pd

from bot.config import Settings, TF_MS, settings as global_settings

from bot.strategy_xnn import (
    Signal, compute_indicators, scan_for_signal, scan_for_short_signal,
)
from bot.universe import AssetTier

SCAN_CANDLES_LIMIT = int(os.getenv("SCAN_CANDLES_LIMIT", "300"))

log = logging.getLogger(__name__)

class Scanner:
    ""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self._last_bar_ts: Dict[str, int] = {}

    def _current_bar_start_ms(self, tf: str) -> int:
        ms = TF_MS.get(tf, 3_600_000)
        now_ms = int(time.time() * 1000)
        return (now_ms // ms) * ms

    def _prev_bar_start_ms(self, tf: str) -> int:
        ms = TF_MS.get(tf, 3_600_000)
        now_ms = int(time.time() * 1000)
        current_bar = (now_ms // ms) * ms
        return current_bar - ms

    def new_bar_closed(self, tf: str) -> bool:
        ""
        prev_bar = self._prev_bar_start_ms(tf)
        last_seen = self._last_bar_ts.get(tf, 0)
        if prev_bar > last_seen:
            self._last_bar_ts[tf] = prev_bar
            log.debug("New bar closed: tf=%s bar_start_ms=%d", tf, prev_bar)
            return True
        return False

    @staticmethod
    def _df_last_ts_ms(df) -> int:
        ""
        try:
            return int(pd.Timestamp(df["time"].iloc[-1]).value // 10**6)
        except Exception:
            return 0

    def bar_age_sec(self, tf: str) -> float:
        ""
        ms = TF_MS.get(tf, 3_600_000)
        now_ms = int(time.time() * 1000)
        current_bar_start = (now_ms // ms) * ms
        return (now_ms - current_bar_start) / 1000.0

    def scan_all_coins(
        self,
        coins: list[AssetTier],
        client,
        open_positions: dict,
        account_coins: Optional[set] = None,
        no_long_symbols: set | None = None,
    ) -> list[Signal]:
        ""
        signals: list[Signal] = []
        s = self.cfg
        account_coins = account_coins or set()
        no_long = no_long_symbols or set()
        signaled_coins: set = set()

        all_scan_tfs = sorted(
            set(s.working_tfs) | set(s.short_enabled_tfs),
            key=lambda t: TF_MS.get(t, 0),
        )

        for tf in all_scan_tfs:
            if not self.new_bar_closed(tf):
                continue

            age_sec = self.bar_age_sec(tf)

            gate = s.bar_age_gate_for(tf)
            if age_sec > gate:
                log.warning(
                    "Bar too stale for %s: age=%.0fs > gate=%ds — skipping scan",
                    tf, age_sec, gate,
                )
                continue

            do_long = tf in s.working_tfs
            do_short = s.short_enabled_for(tf)
            if not (do_long or do_short):
                continue

            lf = s.get_tf_filters(tf)
            sf = s.get_tf_short_filters(tf)
            log.info(
                "Scanning %d coins tf=%s (age=%.0fs) "
                "long=%s[f1=%.2f f2=%.1f f3=%.0f] short=%s[f1=%.2f f2=%.1f f3=%.0f]",
                len(coins), tf, age_sec,
                do_long, lf.f1, lf.f2, lf.f3,
                do_short, sf.f1, sf.f2, sf.f3,
            )

            for asset in coins:
                sym = asset.symbol

                if sym in open_positions or sym in account_coins or sym in signaled_coins:
                    continue

                try:
                    df = client.candles(sym, tf, limit=SCAN_CANDLES_LIMIT)
                except Exception as e:
                    log.warning("candles(%s, %s) failed: %s", sym, tf, e)
                    continue

                if df is None or len(df) < 100:
                    continue

                _expected_ts = self._last_bar_ts.get(tf, 0)
                _last_ts = self._df_last_ts_ms(df)
                if _expected_ts and _last_ts and _last_ts < _expected_ts:
                    if hasattr(client, "invalidate_candles_cache"):
                        client.invalidate_candles_cache(sym, tf)
                        try:
                            df = client.candles(sym, tf, limit=SCAN_CANDLES_LIMIT)
                        except Exception as e:
                            log.warning("fresh refetch candles(%s, %s) failed: %s", sym, tf, e)
                            continue
                        _last_ts = self._df_last_ts_ms(df)
                    if df is None or len(df) < 100 or (_last_ts and _last_ts < _expected_ts):
                        log.warning(
                            "STALE candles %s %s: last closed bar %s < expected %s "
                            "after forced refetch — skipping this bar (parity guard)",
                            sym, tf, _last_ts, _expected_ts,
                        )
                        continue

                try:
                    df = compute_indicators(df)
                except Exception as e:
                    log.warning("compute_indicators(%s, %s) failed: %s", sym, tf, e)
                    continue

                signal = None
                if do_long and sym not in no_long:
                    signal = scan_for_signal(
                        df=df, coin=sym, tf=tf,
                        donchian_k=lf.donchian_k,
                        raw_rr_target=s.raw_rr_target,
                        require_ema50_up=s.require_ema50_up,
                        f1_min_dist_ema20_atr=lf.f1,
                        f2_min_rsi14=lf.f2,
                        f3_max_dollar_vol_usd=lf.f3,
                        tf_max_sl=s.tf_max_sl,
                        min_sl_dist_pct=s.min_sl_dist_pct,
                    )
                if signal is None and do_short:
                    signal = scan_for_short_signal(
                        df=df, coin=sym, tf=tf,
                        donchian_k=sf.donchian_k,
                        raw_rr_target=s.raw_rr_target,
                        require_ema50_down=s.require_ema50_down,
                        f1_min_dist_ema20_atr=sf.f1,
                        f2_max_rsi14=sf.f2,
                        f3_max_dollar_vol_usd=sf.f3,
                        tf_max_sl=s.tf_max_sl,
                        min_sl_dist_pct=s.min_sl_dist_pct,
                    )

                if signal is not None:
                    log.info(
                        "SIGNAL %s %s %s: trigger=%.6f sl=%.6f tp1=%.6f f1_val=%.2f",
                        sym, tf, signal.side, signal.trigger_price,
                        signal.sl_price, signal.tp1_price, signal.f1_dist,
                    )
                    signals.append(signal)
                    signaled_coins.add(sym)

        return signals
