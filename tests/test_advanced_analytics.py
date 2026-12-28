import unittest

import numpy as np
import pandas as pd

from src.advanced_analytics import AdvancedAnalytics
from src.analyzer import TransportationCostOptimizer


class AdvancedAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.analytics = AdvancedAnalytics()

    def test_catalog_is_descriptive_only(self):
        optimizer = TransportationCostOptimizer()
        self.assertTrue(optimizer.load_data(), optimizer.error)
        insights = self.analytics.generate_advanced_insights(optimizer.analysis_df)
        self.assertEqual(set(insights), {"quote_summary"})
        self.assertEqual(insights["quote_summary"]["offer_count"], 1200)
        self.assertEqual(insights["quote_summary"]["route_count"], 40)
        self.assertEqual(self.analytics.generate_advanced_insights(optimizer.trip_df), {})

    def test_risk_uses_high_cost_tail(self):
        data = pd.DataFrame({"Total_Cost": np.arange(1, 1001)})
        risk = self.analytics.monte_carlo_simulation(data, "Total_Cost", iterations=5000)
        samples = risk["simulations"]
        self.assertGreaterEqual(samples.min(), 0)
        for level in (95, 99):
            cutoff = np.percentile(samples, level)
            self.assertEqual(risk[f"var_{level}"], cutoff)
            tail = len(samples) * (100 - level) // 100
            self.assertEqual(risk[f"expected_shortfall_{level}"], np.sort(samples)[-tail:].mean())
        scenarios = risk["scenarios"]
        self.assertGreater(scenarios["worst_case"], scenarios["pessimistic"])
        self.assertLess(scenarios["optimistic"], scenarios["most_likely"])
        with self.assertRaises(ValueError):
            self.analytics.monte_carlo_simulation(data.iloc[:0], "Total_Cost")

    def test_shortfall_does_not_count_all_draws_tied_at_the_cutoff(self):
        data = pd.DataFrame({"Total_Cost": [10] * 99 + [1000]})
        risk = self.analytics.monte_carlo_simulation(data, "Total_Cost", iterations=10000)
        self.assertEqual(risk["var_95"], 10)
        self.assertEqual(risk["expected_shortfall_95"], np.sort(risk["simulations"])[-500:].mean())
        self.assertGreater(risk["expected_shortfall_95"], risk["simulations"].mean())
        one_draw = self.analytics.monte_carlo_simulation(data, "Total_Cost", iterations=1)
        self.assertEqual(one_draw["expected_shortfall_99"], one_draw["simulations"][0])

    def test_scenarios_compare_against_the_baseline(self):
        data = pd.DataFrame({"Service Level": ["Basic", "Plus"], "Total_Cost": [80, 120]})
        discount = {"cost_multipliers": {"service_levels": {"Plus": 0.5}}}
        surcharge = {"cost_multipliers": {"service_levels": {"Plus": 2}}}
        result = self.analytics.scenario_analysis(data, {}, [discount, surcharge])
        self.assertEqual(result["best_scenario"], "scenario_1")
        self.assertEqual(result["max_savings"], 60)
        self.assertEqual(result["scenario_1"]["cost_reduction_percentage"], 30)
        for alternatives in ([], [surcharge]):
            result = self.analytics.scenario_analysis(data, {}, alternatives)
            self.assertEqual(result["best_scenario"], "base_scenario")
            self.assertEqual(result["max_savings"], 0)
        with self.assertRaises(ValueError):
            self.analytics.scenario_analysis(data.drop(columns="Total_Cost"), {}, [])

    def test_daily_forecast_uses_last_position_on_date_index(self):
        # Generate a reproducible ARIMA(1, 1, 1) series for the fitted model.
        noise = np.random.default_rng(7).normal(size=120)
        changes = noise.copy()
        for i in range(1, len(changes)):
            changes[i] += 0.45 * changes[i - 1] + 0.25 * noise[i - 1]
        data = pd.DataFrame({
            "Date": pd.date_range("2023-01-01", periods=len(changes)),
            "Total_Cost": 100 + changes.cumsum(),
        })
        result = self.analytics.time_series_analysis(data, "Date", "Total_Cost")
        forecast = result["forecast"]
        self.assertEqual(len(forecast), 30)
        self.assertEqual(forecast.index[-1], data["Date"].iloc[-1] + pd.Timedelta(days=30))
        insights = self.analytics.generate_advanced_insights(data)
        self.assertAlmostEqual(insights["time_series"]["forecast_next_month"], forecast.iloc[-1])
        with self.assertRaisesRegex(ValueError, "60"):
            self.analytics.time_series_analysis(data.iloc[:59], "Date", "Total_Cost")

    def test_small_sample_and_multivariate_methods(self):
        data = pd.DataFrame({
            "Service Level": ["Basic", "Basic", "Plus", "Plus"],
            "Total_Cost": [10, 12, 30, 32], "Distance btw": [1, 1, 3, 4],
        })
        features = ["Total_Cost", "Distance btw"]
        analysis = self.analytics.statistical_significance_testing(data, "Service Level", "Total_Cost")
        self.assertTrue(analysis["anova"]["significant"])
        clusters = self.analytics.clustering_analysis(data, features)
        self.assertEqual(len(clusters["cluster_labels"]), len(data))
        self.assertEqual(clusters["n_clusters"], 2)
        with self.assertRaises(ValueError):
            self.analytics.clustering_analysis(data.iloc[:2], features)
        pca = self.analytics.principal_component_analysis(data, features)
        self.assertGreaterEqual(pca["cumulative_variance_ratio"][-1], 0.95)
        detected = self.analytics.anomaly_detection(data, features)
        self.assertEqual(len(detected["anomaly_labels"]), len(data))
        self.assertListEqual(data.columns.tolist(), ["Service Level", "Total_Cost", "Distance btw"])
