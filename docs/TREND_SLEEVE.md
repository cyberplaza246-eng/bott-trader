# Trend sleeve (trend_revamp) — added 2026-12-30, LIVE OFF by default

Ported from the shadow forward test lane 1 (rules frozen 2026-11-24).
Code: `src/strategies/trend_sleeve.py`. Signal only — the module places
no orders and imports no broker code.

## Rules (unchanged from frozen shadow test)

- 15m RTH bars. Long onset: ADX(14) >= 25, EMA20 > EMA50,
  close > EMA200, +DI > -DI. Mirror for shorts. Onset bar only.
- No signal on bars starting after 15:15 ET.
- Entry at next bar open; stop 2.0 x ATR(14); target 1.5R;
  trail 4.0 x ATR(14) frozen at entry; flat 16:00 ET; 1 contract.

## Flags (both default OFF)

- `TREND_SLEEVE_ENABLED=1` — sleeve produces signals.
- `TREND_SLEEVE_LIVE=1` — signals marked live. Without it, paper only.

Nothing is wired into a live runner by this change. Turning LIVE on
needs a funded account, a hard daily loss cap, and Carib's explicit go.

## Shadow record at port time (2026-12-30, hypothetical, no orders)

31 trades, 58.1% win rate, PF 1.611, expectancy +$99.86/trade,
net +$3,095.58, max drawdown -$1,571.03, worst day -$885.97.
Out-of-sample backtest (2026-01-01 to 2026-09-21): 107 trades,
PF 1.178, +$20.91/trade, max drawdown -$4,736 at 1 MNQ.
