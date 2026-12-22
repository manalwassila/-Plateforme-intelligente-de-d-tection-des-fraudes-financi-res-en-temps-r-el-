import unittest

from fraudshield.backtest import _metric_stability


class TemporalBacktestTests(unittest.TestCase):
    def test_metric_stability_reports_mean_range_and_spread(self):
        periods = [
            {
                "metrics": {
                    "precision": 0.8,
                    "recall": 0.7,
                    "f1": 0.75,
                    "roc_auc": 0.9,
                    "pr_auc": 0.6,
                }
            },
            {
                "metrics": {
                    "precision": 1.0,
                    "recall": 0.9,
                    "f1": 0.9,
                    "roc_auc": 0.95,
                    "pr_auc": 0.8,
                }
            },
        ]

        stability = _metric_stability(periods)

        self.assertAlmostEqual(stability["f1"]["mean"], 0.825)
        self.assertEqual(stability["f1"]["minimum"], 0.75)
        self.assertEqual(stability["f1"]["maximum"], 0.9)
        self.assertAlmostEqual(stability["f1"]["spread"], 0.15)


if __name__ == "__main__":
    unittest.main()
