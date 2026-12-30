"""Frozen trend sleeve (trend_revamp) — signal only, no orders.

Ported 2026-12-30 from the shadow forward test
(~/workspace/topstep/backtest/forward_test.py lane 1, rules frozen
2026-11-24 in strategy_search.py gen_trend). Rules are unchanged:

- 15m bars, RTH. Long onset: ADX(14) >= 25, EMA20 > EMA50,
  close > EMA200, +DI > -DI. Mirror for shorts.
- Onset only: first bar where the condition turns true.
- No signal after 15:15 ET bar start (start_min > 915 skipped).
- Entry: open of next bar. Initial stop 2.0 x ATR(14) (signal bar),
  target 1.5R, trailing stop 4.0 x ATR(14) frozen at entry value,
  flat at session end (16:00 ET). 1 contract in the shadow test.

Safety: this module NEVER places orders and imports no broker code.
It only returns a Signal describing the planned trade. Execution,
if ever wired up, is the caller's job and must check the flags:

- TREND_SLEEVE_ENABLED (default OFF): sleeve produces signals at all.
- TREND_SLEEVE_LIVE (default OFF): signals may be routed live.
  With LIVE off, signals are paper/shadow only.

Forward record at port time (2026-12-30, shadow, no orders):
31 trades, 58.1% win rate, PF 1.611, expectancy +$99.86,
net +$3,095.58, max drawdown -$1,571.03. Profitable in shadow is
not proof live; keep LIVE off until Carib explicitly turns it on
with a funded account and a hard loss cap.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

ADX_MIN = 25.0
STOP_ATR_MULT = 2.0
TARGET_R = 1.5
TRAIL_ATR_MULT = 4.0
LAST_SIGNAL_START_MIN = 915  # 15:15 ET


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class TrendSleeveConfig:
    enabled: bool = False   # default OFF
    live: bool = False      # default OFF: paper/shadow only
    contracts: int = 1

    @classmethod
    def from_env(cls) -> "TrendSleeveConfig":
        return cls(
            enabled=_env_flag("TREND_SLEEVE_ENABLED"),
            live=_env_flag("TREND_SLEEVE_LIVE"),
        )

    @property
    def mode(self) -> str:
        if not self.enabled:
            return "off"
        return "live" if self.live else "paper"


@dataclass(frozen=True)
class Signal:
    direction: int          # +1 long, -1 short
    signal_close: float     # planned entry reference (signal bar close)
    stop: float
    target: float
    risk_pts: float
    atr: float
    trail_mult: float = TRAIL_ATR_MULT
    mode: str = "paper"     # "paper" unless config.live and enabled


def _ema(values, n):
    k = 2.0 / (n + 1)
    out, prev = [], None
    for v in values:
        prev = v if prev is None else prev + k * (v - prev)
        out.append(prev)
    return out


def _wilder(values, n):
    out, prev = [], None
    for v in values:
        prev = v if prev is None else prev + (v - prev) / n
        out.append(prev)
    return out


def indicators(bars):
    """EMA20/50/200, ATR/ADX/+DI/-DI(14) matching strategy_search.py.

    bars: sequence of dicts with open/high/low/close (15m, chronological).
    Returns list of dicts aligned with bars.
    """
    closes = [float(b["close"]) for b in bars]
    highs = [float(b["high"]) for b in bars]
    lows = [float(b["low"]) for b in bars]
    ema20, ema50, ema200 = _ema(closes, 20), _ema(closes, 50), _ema(closes, 200)
    tr, pdm, ndm = [], [], []
    for i in range(len(bars)):
        pc = closes[i - 1] if i else closes[i]
        tr.append(max(highs[i] - lows[i], abs(highs[i] - pc), abs(lows[i] - pc)))
        if i == 0:
            pdm.append(0.0); ndm.append(0.0)
        else:
            up, dn = highs[i] - highs[i - 1], lows[i - 1] - lows[i]
            pdm.append(up if (up > dn and up > 0) else 0.0)
            ndm.append(dn if (dn > up and dn > 0) else 0.0)
    atr = _wilder(tr, 14)
    s_tr, s_p, s_n = _wilder(tr, 14), _wilder(pdm, 14), _wilder(ndm, 14)
    dx = []
    for i in range(len(bars)):
        if s_tr[i] == 0:
            dx.append(0.0); continue
        pdi, ndi = 100 * s_p[i] / s_tr[i], 100 * s_n[i] / s_tr[i]
        dx.append(100 * abs(pdi - ndi) / (pdi + ndi) if (pdi + ndi) else 0.0)
    adx = _wilder(dx, 14)
    return [
        {"ema20": ema20[i], "ema50": ema50[i], "ema200": ema200[i],
         "atr": atr[i], "adx": adx[i],
         "pdi": 100 * s_p[i] / s_tr[i] if s_tr[i] else 0.0,
         "ndi": 100 * s_n[i] / s_tr[i] if s_tr[i] else 0.0,
         "close": closes[i]}
        for i in range(len(bars))
    ]


def _condition(ind) -> int:
    """+1 long condition, -1 short condition, 0 none."""
    if ind["adx"] < ADX_MIN:
        return 0
    if ind["ema20"] > ind["ema50"] and ind["close"] > ind["ema200"] and ind["pdi"] > ind["ndi"]:
        return 1
    if ind["ema20"] < ind["ema50"] and ind["close"] < ind["ema200"] and ind["ndi"] > ind["pdi"]:
        return -1
    return 0


def evaluate(bars, config: TrendSleeveConfig | None = None):
    """Return a Signal if the LAST bar is a trend onset, else None.

    Disabled config always returns None. Signal.mode is "live" only
    when both enabled and live flags are on; otherwise "paper".
    This function places no orders.
    """
    cfg = config or TrendSleeveConfig.from_env()
    if not cfg.enabled or len(bars) < 2:
        return None
    last = bars[-1]
    start_min = last.get("start_min")
    if start_min is not None and start_min > LAST_SIGNAL_START_MIN:
        return None
    inds = indicators(bars)
    direction = _condition(inds[-1])
    if direction == 0 or _condition(inds[-2]) != 0:
        return None  # no signal, or not an onset
    atr = inds[-1]["atr"]
    if atr <= 0:
        return None
    close = inds[-1]["close"]
    risk = STOP_ATR_MULT * atr
    return Signal(
        direction=direction,
        signal_close=close,
        stop=close - direction * risk,
        target=close + direction * TARGET_R * risk,
        risk_pts=risk,
        atr=atr,
        mode="live" if cfg.live else "paper",
    )
