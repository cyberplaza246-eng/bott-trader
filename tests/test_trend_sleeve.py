import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from strategies.trend_sleeve import TrendSleeveConfig, evaluate, indicators


def bars_from_closes(closes, start_min=600):
    return [{"open": c, "high": c + 1, "low": c - 1, "close": c,
             "start_min": start_min} for c in closes]


class TestTrendSleeve(unittest.TestCase):
    def test_default_off_no_signal(self):
        bars = bars_from_closes([100 + i for i in range(300)])
        self.assertIsNone(evaluate(bars))  # env flags unset -> off
        self.assertEqual(TrendSleeveConfig().mode, "off")
        self.assertFalse(TrendSleeveConfig().enabled)
        self.assertFalse(TrendSleeveConfig().live)

    def test_paper_mode_when_enabled_not_live(self):
        cfg = TrendSleeveConfig(enabled=True, live=False)
        self.assertEqual(cfg.mode, "paper")
        bars = bars_from_closes([100 + i * 0.5 for i in range(300)])
        sig = evaluate(bars, cfg)
        if sig is not None:  # onset timing depends on series
            self.assertEqual(sig.mode, "paper")

    def test_flat_market_no_signal(self):
        cfg = TrendSleeveConfig(enabled=True)
        bars = bars_from_closes([100.0] * 300)
        self.assertIsNone(evaluate(bars, cfg))

    def test_late_bar_no_signal(self):
        cfg = TrendSleeveConfig(enabled=True)
        bars = bars_from_closes([100 + i for i in range(300)], start_min=930)
        self.assertIsNone(evaluate(bars, cfg))

    def test_signal_math_on_onset(self):
        # Long flat warmup then steady climb: find an onset bar and
        # verify stop/target/risk math on it.
        cfg = TrendSleeveConfig(enabled=True, live=True)
        closes = [100.0] * 250 + [100 + i * 2 for i in range(1, 80)]
        found = None
        for end in range(252, len(closes) + 1):
            sig = evaluate(bars_from_closes(closes[:end]), cfg)
            if sig is not None:
                found = sig
                break
        self.assertIsNotNone(found, "expected a long onset in climb")
        self.assertEqual(found.direction, 1)
        self.assertEqual(found.mode, "live")
        self.assertAlmostEqual(found.risk_pts, 2.0 * found.atr)
        self.assertAlmostEqual(found.stop, found.signal_close - found.risk_pts)
        self.assertAlmostEqual(found.target,
                               found.signal_close + 1.5 * found.risk_pts)

    def test_indicators_shape(self):
        bars = bars_from_closes([100 + i for i in range(50)])
        inds = indicators(bars)
        self.assertEqual(len(inds), 50)
        self.assertGreater(inds[-1]["ema20"], inds[-1]["ema50"])


if __name__ == "__main__":
    unittest.main()
