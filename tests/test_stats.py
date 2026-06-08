import unittest

from bitchange.research import stats


class StatsTest(unittest.TestCase):
    def test_sharpe_zero_for_constant_series(self) -> None:
        self.assertEqual(stats.sharpe_ratio([0.01, 0.01, 0.01]), 0.0)

    def test_sharpe_positive_for_positive_drift(self) -> None:
        self.assertGreater(stats.sharpe_ratio([0.02, 0.01, 0.03, 0.015]), 0.0)

    def test_t_statistic_grows_with_consistency(self) -> None:
        noisy = stats.t_statistic([0.05, -0.04, 0.06, -0.03, 0.05])
        clean = stats.t_statistic([0.021, 0.019, 0.020, 0.022, 0.018])
        # A tight positive series has a much larger t than a sign-flipping one.
        self.assertGreater(clean, noisy)

    def test_p_value_low_for_strong_consistent_edge(self) -> None:
        returns = [0.03, 0.02, 0.025, 0.028, 0.022, 0.031]
        self.assertLess(stats.two_sided_p_value(returns), 0.05)

    def test_p_value_high_for_noise(self) -> None:
        returns = [0.05, -0.05, 0.04, -0.06, 0.05, -0.04]
        self.assertGreater(stats.two_sided_p_value(returns), 0.20)

    def test_psr_increases_with_sample_size(self) -> None:
        short = stats.probabilistic_sharpe_ratio(0.5, 10, 0.0, 3.0)
        long = stats.probabilistic_sharpe_ratio(0.5, 100, 0.0, 3.0)
        self.assertGreater(long, short)

    def test_expected_max_sharpe_grows_with_trials(self) -> None:
        few = stats.expected_max_sharpe(0.25, 5)
        many = stats.expected_max_sharpe(0.25, 500)
        self.assertGreater(many, few)

    def test_deflated_sharpe_penalises_more_trials(self) -> None:
        # Same observed Sharpe; searching more variants must lower the DSR.
        few = stats.deflated_sharpe_ratio(0.6, 50, 0.0, 3.0, n_trials=2, variance_of_trials=0.25)
        many = stats.deflated_sharpe_ratio(0.6, 50, 0.0, 3.0, n_trials=1000, variance_of_trials=0.25)
        self.assertGreater(few, many)

    def test_deflated_sharpe_bounded_unit_interval(self) -> None:
        value = stats.deflated_sharpe_ratio(1.2, 40, -0.5, 5.0, n_trials=100, variance_of_trials=0.3)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
