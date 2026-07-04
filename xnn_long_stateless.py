""
from __future__ import annotations
from typing import Optional
from harness.strategy import BaseStrategy, Signal, Context, ExitDecision, Position

TF_MAX_SL = {"15m": 0.04, "30m": 0.05, "1h": 0.06, "2h": 0.07,
             "4h": 0.08, "8h": 0.10, "1d": 0.15, "1W": 0.25}

_EMA_SEED_I = 20

class Strategy(BaseStrategy):
    name = "xnn_long_stateless"

    default_config: dict = {
        "emf": 34, "ems": 55,
        "ema_adaptive": False,
        "ema_candidates": [[34, 55], [55, 89], [89, 144], [144, 233], [233, 377], [377, 610]],
        "ema_fit_window": 60, "ema_min_slope_atr": 0.5,
        "use_trend_gate": False,
        "slope_lookback": 20, "slope_thr": 0.30,
        "er_window": 20, "er_thr": 0.35,
        "sl_lookback": 10, "sl_atr_buf": 1.0,
        "min_sl_dist_pct": 0.005, "max_sl_dist_pct": 0.15,
        "exit_mode": "trail", "raw_rr_target": 1.618, "atr_mult": 5.0,
        "max_hold_bars": 0,
        "min_signal_idx": 1,
        "sig_min_gap_bars": 0,
        "sig_min_height_pct": 0.0,
        "sig_min_rally_pct": 0.0,
        "rs_top_frac": 0.0,
        "min_price": 0.0,
        "clean_lk": 0,
        "min_sep_pct": 0.0,
        "corr_touch_lk": 0,
        "slow_slope_lk": 0,
        "xs": {"rank_col": None, "dist_col": None},
        "max_concurrent": 5, "allow_long": True, "allow_short": False,
        "allow_ungated": False,
        "entry": {"simulate_cap_breach": True},
    }

    def __init__(self, config: dict):
        super().__init__(config)
        self._assert_canonical_gates()

        self._ebar = {}; self._hh = {}; self._ll = {}

        self._ema_cache: dict = {}

    def _assert_canonical_gates(self):

        c = self.config
        if bool(c.get("allow_ungated", False)):
            import sys
            print("WARNING xnn_long_stateless: allow_ungated=True -> WITHOUT canonical gates "
                  "(bare reclaim, NOT xnn); numbers are NOT an xnn edge.", file=sys.stderr)
            return
        miss = []
        if int(c.get("min_signal_idx", 1) or 1) < 2: miss.append("min_signal_idx>=2")
        if int(c.get("corr_touch_lk", 0) or 0) <= 0: miss.append("corr_touch_lk>0")
        if int(c.get("slow_slope_lk", 0) or 0) <= 0: miss.append("slow_slope_lk>0")
        if float(c.get("sig_min_rally_pct", 0.0) or 0.0) <= 0: miss.append("sig_min_rally_pct>0")
        if miss:
            raise ValueError("xnn_long_stateless WITHOUT canonical entry gates: missing " +
                ", ".join(miss) + ". xnn is DEFINED by these (2nd-correction reclaim that TESTS "
                "the slow EMA). Use --config xnn_us_1d or set them; to test ungated set allow_ungated=true.")

    def configure_for_tf(self, tf):
        cap = TF_MAX_SL.get(tf)
        if cap is not None:
            self.config["max_sl_dist_pct"] = cap

    def _emas(self, w):
        ""
        return self._emas_pair(w, int(self.config["emf"]), int(self.config["ems"]))

    def _emas_pair(self, w, f, s):
        ""
        cl = w.close
        n = len(cl)
        key = (id(cl), n, f, s)
        hit = self._ema_cache.get(key)
        if hit is not None:
            return hit
        kf = 2.0 / (f + 1)
        ks = 2.0 / (s + 1)
        ef = [None] * n
        es = [None] * n
        seed = _EMA_SEED_I
        if seed >= n:
            self._ema_cache[key] = (ef, es)
            return ef, es
        pf = ps = cl[seed]
        ef[seed] = pf; es[seed] = ps
        for k in range(seed + 1, n):
            c = cl[k]
            pf = pf + kf * (c - pf)
            ps = ps + ks * (c - ps)
            ef[k] = pf; es[k] = ps
        if len(self._ema_cache) > 256:
            self._ema_cache.pop(next(iter(self._ema_cache)))
        self._ema_cache[key] = (ef, es)
        return ef, es

    def _select_ema_pair(self, w, i):
        ""
        cfg = self.config
        cands = cfg.get("ema_candidates") or [[int(cfg["emf"]), int(cfg["ems"])]]
        W = int(cfg.get("ema_fit_window", 60) or 60)
        min_slope = float(cfg.get("ema_min_slope_atr", 0.0) or 0.0)
        atr = w.atr14[i] if i < len(w.atr14) else 0.0
        best = None
        best_score = None
        for pair in cands:
            f, s = int(pair[0]), int(pair[1])
            ef, es = self._emas_pair(w, f, s)
            j0 = i - W
            if j0 < _EMA_SEED_I or i >= len(es) or es[i] is None or es[j0] is None or ef[i] is None:
                continue
            if atr > 0 and abs(es[i] - es[j0]) < min_slope * atr:
                continue
            above = below = crosses = nbar = 0
            prev = None
            for kk in range(j0, i + 1):
                a, b, c = ef[kk], es[kk], w.close[kk]
                if a is None or b is None:
                    continue
                nbar += 1
                if c >= b:
                    above += 1
                else:
                    below += 1
                sign = 1 if a > b else -1
                if prev is not None and sign != prev:
                    crosses += 1
                prev = sign
            if nbar < W // 2:
                continue
            score = (max(above, below) / nbar) - (crosses / nbar)
            if best_score is None or score > best_score:
                best_score = score
                best = (ef, es)
        return best if best is not None else (None, None)

    def _qualifying_pairs(self, w, i):
        ""
        cfg = self.config
        cands = cfg.get("ema_candidates") or [[int(cfg["emf"]), int(cfg["ems"])]]
        W = int(cfg.get("ema_fit_window", 60) or 60)
        min_slope = float(cfg.get("ema_min_slope_atr", 0.0) or 0.0)
        max_xf = float(cfg.get("ema_fit_max_cross_frac", 0.05) or 0.05)
        min_os = float(cfg.get("ema_fit_min_onesided", 0.70) or 0.70)
        atr = w.atr14[i] if i < len(w.atr14) else 0.0
        out = []
        for pair in cands:
            f, s = int(pair[0]), int(pair[1])
            ef, es = self._emas_pair(w, f, s)
            j0 = i - W
            if j0 < _EMA_SEED_I or i >= len(es) or es[i] is None or es[j0] is None or ef[i] is None:
                continue
            if atr > 0 and abs(es[i] - es[j0]) < min_slope * atr:
                continue
            above = below = crosses = nbar = 0
            prev = None
            for kk in range(j0, i + 1):
                a, b, c = ef[kk], es[kk], w.close[kk]
                if a is None or b is None:
                    continue
                nbar += 1
                if c >= b:
                    above += 1
                else:
                    below += 1
                sign = 1 if a > b else -1
                if prev is not None and sign != prev:
                    crosses += 1
                prev = sign
            if nbar < W // 2:
                continue
            if crosses <= max_xf * nbar and (max(above, below) / nbar) >= min_os:
                out.append((ef, es))
        return out

    def _er(self, w, i, n):
        if i < n:
            return 0.0
        change = abs(w.close[i] - w.close[i - n])
        vol = sum(abs(w.close[k] - w.close[k - 1]) for k in range(i - n + 1, i + 1))
        return change / vol if vol > 0 else 0.0

    def _strong(self, w, i, up):
        cfg = self.config; atr = w.atr14[i]; lb = int(cfg["slope_lookback"])
        if atr <= 0 or i < lb:
            return False
        slope = (w.ema200[i] - w.ema200[i - lb]) / atr
        if self._er(w, i, int(cfg["er_window"])) < float(cfg["er_thr"]):
            return False
        return slope >= float(cfg["slope_thr"]) if up else slope <= -float(cfg["slope_thr"])

    def _rs_ok(self, w, i, side):
        frac = float(self.config.get("rs_top_frac", 0.0) or 0.0)
        if frac <= 0:
            return True
        rs = getattr(w, "xs_mom_rank", None)
        if rs is None or i >= len(rs):
            return True
        v = rs[i]
        if v != v:
            return False
        return v >= (1.0 - frac) if side == "long" else v <= frac

    def _clean_ok(self, w, ef, es, i, efk, esk, c, side="long"):
        ""
        cfg = self.config
        clk = int(cfg.get("clean_lk", 0) or 0)
        if clk > 0:
            if i - _EMA_SEED_I < clk:
                return False
            for k in range(i - clk + 1, i + 1):
                a, b = ef[k], es[k]
                if a is None or b is None:
                    return False
                if ((a - b) if side == "long" else (b - a)) <= 0:
                    return False
        ms = float(cfg.get("min_sep_pct", 0.0) or 0.0)
        if ms > 0 and c > 0 and (((efk - esk) if side == "long" else (esk - efk)) / c) < ms:
            return False
        return True

    def _corr_ok(self, w, ef, es, i, esk):
        ""
        cfg = self.config
        clk = int(cfg.get("corr_touch_lk", 0) or 0)
        if clk > 0:

            if es[i - 1] is not None and w.close[i - 1] < es[i - 1]:
                return False
            lo_min = w.low[i - 1]
            k = i - 2
            steps = 1
            while k >= _EMA_SEED_I and steps < clk:
                efk, eskk = ef[k], es[k]
                if efk is None or w.close[k] >= efk:
                    break
                if eskk is not None and w.close[k] < eskk:
                    return False
                if w.low[k] < lo_min:
                    lo_min = w.low[k]
                k -= 1
                steps += 1
            if lo_min > esk:
                return False
        slk = int(cfg.get("slow_slope_lk", 0) or 0)
        if slk > 0:
            j = i - slk
            if j < _EMA_SEED_I or es[j] is None or esk <= es[j]:
                return False
        return True

    def _corr_ok_short(self, w, ef, es, i, esk):
        ""
        cfg = self.config
        clk = int(cfg.get("corr_touch_lk", 0) or 0)
        if clk > 0:
            if es[i - 1] is not None and w.close[i - 1] > es[i - 1]:
                return False
            hi_max = w.high[i - 1]
            k = i - 2
            steps = 1
            while k >= _EMA_SEED_I and steps < clk:
                efk, eskk = ef[k], es[k]
                if efk is None or w.close[k] <= efk:
                    break
                if eskk is not None and w.close[k] > eskk:
                    return False
                if w.high[k] > hi_max:
                    hi_max = w.high[k]
                k -= 1
                steps += 1
            if hi_max < esk:
                return False
        slk = int(cfg.get("slow_slope_lk", 0) or 0)
        if slk > 0:
            j = i - slk
            if j < _EMA_SEED_I or es[j] is None or esk >= es[j]:
                return False
        return True

    def _qual_short(self, w, ef, es, i):
        ""
        cfg = self.config
        efk, esk = ef[i], es[i]
        if efk is None or esk is None:
            return False
        c = w.close[i]; cp = w.close[i - 1]; atr = w.atr14[i]
        short_reclaim = (efk < esk and cp > efk and c < efk)
        if not (short_reclaim and atr > 0):
            return False
        gate = cfg.get("use_trend_gate", False)
        if gate and not self._strong(w, i, False):
            return False
        if not self._clean_ok(w, ef, es, i, efk, esk, c, side="short"):
            return False
        if not self._corr_ok_short(w, ef, es, i, esk):
            return False
        return True

    def _qual_long(self, w, ef, es, i):
        ""
        cfg = self.config
        efk, esk = ef[i], es[i]
        if efk is None or esk is None:
            return False
        c = w.close[i]; cp = w.close[i - 1]; atr = w.atr14[i]
        long_reclaim = (efk > esk and cp < efk and c > efk)
        if not (long_reclaim and atr > 0):
            return False
        gate = cfg.get("use_trend_gate", False)
        if gate and not self._strong(w, i, True):
            return False
        if not self._clean_ok(w, ef, es, i, efk, esk, c):
            return False
        if not self._corr_ok(w, ef, es, i, esk):
            return False
        return True

    def _series_count_at(self, w, ef, es, i):
        ""
        cfg = self.config
        efi, esi = ef[i], es[i]
        if efi is None or esi is None:
            return 0, False
        ci = w.close[i]

        if efi <= esi or ci < esi:
            return 0, False
        gap = int(cfg.get("sig_min_gap_bars", 0) or 0)
        hp = float(cfg.get("sig_min_height_pct", 0.0) or 0.0)
        rally = float(cfg.get("sig_min_rally_pct", 0.0) or 0.0)

        start = None
        b = i - 1
        while b >= _EMA_SEED_I:
            efb, esb = ef[b], es[b]
            if efb is None or esb is None:
                start = b + 1
                break
            if efb <= esb or w.close[b] < esb:
                start = b + 1
                break
            b -= 1
        if start is None:
            start = _EMA_SEED_I

        count = 0
        last_bar = None; last_px = None
        up_leg = False
        pulled_back = False
        for k in range(start, i + 1):
            efk, esk = ef[k], es[k]

            if efk is None or esk is None or efk <= esk or w.close[k] < esk:
                count = 0; last_bar = last_px = None
                up_leg = False; pulled_back = False
                continue
            ck = w.close[k]

            if last_px is not None:
                if ck >= last_px * (1.0 + rally):
                    up_leg = True
                if up_leg and ck < efk:
                    pulled_back = True
            if self._qual_long(w, ef, es, k):
                if last_bar is None:
                    sep_ok = True
                else:

                    sep_ok = ((k - last_bar) >= gap
                              and up_leg and pulled_back
                              and ck >= last_px * (1.0 + hp))
                if sep_ok:
                    count += 1
                    last_bar = k; last_px = ck
                    up_leg = False; pulled_back = False
        counted_now = (last_bar == i)
        return count, counted_now

    def maybe_enter(self, ctx: Context) -> Optional[Signal]:
        w = ctx.window; i = w.i; cfg = self.config; coin = ctx.coin
        if i < int(cfg["ems"]) + 2 or i < _EMA_SEED_I + 2:
            return None
        if cfg.get("ema_adaptive", False):
            if str(cfg.get("ema_adaptive_mode", "best")) == "union":
                pairs = self._qualifying_pairs(w, i)
            else:
                ef0, es0 = self._select_ema_pair(w, i)
                pairs = [(ef0, es0)] if ef0 is not None else []
        else:
            pairs = [self._emas(w)]
        if not pairs:
            return None
        c = w.close[i]; atr = w.atr14[i]
        if len(ctx.open_positions) >= cfg.get("max_concurrent", 5):
            return None
        if atr <= 0:
            return None
        if c < float(cfg.get("min_price", 0.0) or 0.0):
            return None
        msi = int(cfg.get("min_signal_idx", 1) or 1)
        k = int(cfg["sl_lookback"]); buf = float(cfg["sl_atr_buf"])
        mn, mx = float(cfg["min_sl_dist_pct"]), float(cfg["max_sl_dist_pct"])
        for ef, es in pairs:
            if i >= len(ef) or ef[i] is None:
                continue
            if cfg.get("allow_long", True):
                count, counted_now = self._series_count_at(w, ef, es, i)
                if counted_now and count >= msi and self._rs_ok(w, i, "long"):
                    sl = min(w.low[i - k:i + 1]) - buf * atr
                    if sl < c:
                        d = (c - sl) / c
                        if mn <= d <= mx:
                            return Signal(side="long", entry_price=c, sl_price=sl, pattern="xnn_long")
            if cfg.get("allow_short", False):

                cnt_s, counted_s = self._series_count_short_at(w, ef, es, i)
                if counted_s and cnt_s >= msi and self._rs_ok(w, i, "short"):
                    sl = max(w.high[i - k:i + 1]) + buf * atr
                    if sl > c:
                        d = (sl - c) / c
                        if mn <= d <= mx:
                            return Signal(side="short", entry_price=c, sl_price=sl, pattern="xnn_short")
        return None

    def _series_count_short_at(self, w, ef, es, i):
        ""
        cfg = self.config
        efi, esi = ef[i], es[i]
        if efi is None or esi is None:
            return 0, False
        ci = w.close[i]
        if efi >= esi or ci > esi:
            return 0, False
        gap = int(cfg.get("sig_min_gap_bars", 0) or 0)
        hp = float(cfg.get("sig_min_height_pct", 0.0) or 0.0)
        rally = float(cfg.get("sig_min_rally_pct", 0.0) or 0.0)
        start = None
        b = i - 1
        while b >= _EMA_SEED_I:
            efb, esb = ef[b], es[b]
            if efb is None or esb is None:
                start = b + 1; break
            if efb >= esb or w.close[b] > esb:
                start = b + 1; break
            b -= 1
        if start is None:
            start = _EMA_SEED_I

        count = 0
        last_bar = None; last_px = None
        down_leg = False
        pushed_up = False
        for k in range(start, i + 1):
            efk, esk = ef[k], es[k]
            if efk is None or esk is None or efk >= esk or w.close[k] > esk:
                count = 0; last_bar = last_px = None
                down_leg = False; pushed_up = False
                continue
            ck = w.close[k]
            if last_px is not None:
                if ck <= last_px * (1.0 - rally):
                    down_leg = True
                if down_leg and ck > efk:
                    pushed_up = True
            if self._qual_short(w, ef, es, k):
                if last_bar is None:
                    sep_ok = True
                else:
                    sep_ok = ((k - last_bar) >= gap
                              and down_leg and pushed_up
                              and ck <= last_px * (1.0 - hp))
                if sep_ok:
                    count += 1
                    last_bar = k; last_px = ck
                    down_leg = False; pushed_up = False
        counted_now = (last_bar == i)
        return count, counted_now

    def maybe_exit(self, pos, ctx) -> Optional[ExitDecision]:
        cfg = self.config; mode = cfg.get("exit_mode", "trail")
        w = ctx.window; i = w.i; coin = ctx.coin
        lng = (pos.side == "long")
        if mode == "fixed_rr":
            dd = (pos.entry_price - pos.sl_initial) if lng else (pos.sl_initial - pos.entry_price)
            if dd > 0:
                rr = float(cfg["raw_rr_target"])
                if lng:
                    tp = pos.entry_price + rr * dd
                    if w.high[i] >= tp:
                        return ExitDecision(exit_price=tp, reason="tp_fixed")
                else:
                    tp = pos.entry_price - rr * dd
                    if w.low[i] <= tp:
                        return ExitDecision(exit_price=tp, reason="tp_fixed")
        elif mode == "atr_vstop":
            key = (coin, getattr(pos, "entry_ts", id(pos)))
            atr = w.atr14[i] if i < len(w.atr14) else 0.0
            if lng:
                hh = self._hh.get(key, pos.entry_price)
                if w.high[i] > hh:
                    hh = w.high[i]
                self._hh[key] = hh
                stop = hh - atr * float(cfg["atr_mult"])
                if atr > 0 and w.low[i] <= stop:
                    self._hh.pop(key, None)
                    return ExitDecision(exit_price=stop, reason="atr_vstop")
            else:
                ll = self._ll.get(key, pos.entry_price)
                if w.low[i] < ll:
                    ll = w.low[i]
                self._ll[key] = ll
                stop = ll + atr * float(cfg["atr_mult"])
                if atr > 0 and w.high[i] >= stop:
                    self._ll.pop(key, None)
                    return ExitDecision(exit_price=stop, reason="atr_vstop")
        mhb = int(cfg.get("max_hold_bars", 0) or 0)
        if mhb > 0 and i - self._ebar.get(coin, i) >= mhb:
            return ExitDecision(exit_price=w.close[i], reason="time")
        return None

    def use_rust_tp_path(self):
        return False

    def on_position_opened(self, coin, signal, bar_idx):
        self._ebar[coin] = bar_idx

    def on_position_closed(self, coin):
        self._ebar.pop(coin, None)
