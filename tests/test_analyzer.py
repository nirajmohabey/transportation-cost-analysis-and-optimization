from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.analyzer import TransportationCostOptimizer


DATA = Path(__file__).resolve().parents[1] / "data"


class TransportationAnalysisTests(unittest.TestCase):
    def test_bundled_data_reconciles_all_carriers(self):
        optimizer = TransportationCostOptimizer()
        self.assertTrue(optimizer.load_data(), optimizer.error)
        offers, trips = optimizer.analysis_df, optimizer.trip_df
        self.assertEqual((offers["Route ID"].nunique(), len(offers), len(trips)), (40, 1200, 40))
        self.assertNotIn("Delays", offers)
        self.assertNotIn("Total_Cost", trips)
        self.assertNotIn("Service Level", trips)
        self.assertTrue((trips["Actual_Duration"] == trips["Estimated Time"] + trips["Delays"]).all())

        expected = pd.read_csv(DATA / "trips.csv").groupby("Company ID")["Delays"]
        performance = optimizer.get_company_performance_analysis()
        pd.testing.assert_series_equal(performance["Trip_Count"], expected.size(), check_names=False)
        pd.testing.assert_series_equal(performance["Avg_Delay"], expected.mean().round(2), check_names=False)
        self.assertEqual(performance.loc[1, "Avg_Delay"], 44.5)
        self.assertNotIn("Performance_Score", performance)
        self.assertTrue(optimizer.get_route_optimization_recommendations()["savings_opportunities"].empty)
        report = optimizer.generate_optimization_report()
        for text in (
            "Distinct quoted routes: 40", "Service offers: 1200",
            "Distinct traveled routes: 40", "Recorded trips: 40", "Average delay: -3.60 min",
            "No positive quote differences in this selection.",
        ):
            self.assertIn(text, report)
        self.assertNotIn("66.7%", report)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.optimizer = TransportationCostOptimizer(self.folder)
        # Same endpoints, two transport modes. Only one comparable quote gap.
        self.routes = pd.DataFrame(
            [["A", "B", "Air", 100, 1], ["A", "B", "Sea", 200, 2]],
            columns=pd.read_csv(DATA / "routes.csv", nrows=0).columns,
        )
        self.services = pd.DataFrame(
            [[1, "Alpha", 1, "Basic", 1.0], [1, "Alpha", 1, "Express", 2.0],
             [1, "Beta", 2, "Basic", 0.8], [2, "Alpha", 1, "Basic", 0.1],
             [2, "Gamma", 3, "Basic", 0.1]],
            columns=pd.read_csv(DATA / "services.csv", nrows=0).columns,
        )
        self.trips = pd.DataFrame(
            [[1, 1, "2024-02-01 11:00:00", "2024-02-01 12:10:00", 60, 10],
             [1, 1, "2024-02-02 11:00:00", "2024-02-02 11:40:00", 60, -20],
             [1, 2, "2024-02-03 11:00:00", "2024-02-03 12:30:00", 60, 30]],
            columns=pd.read_csv(DATA / "trips.csv", nrows=0).columns,
        )
        self.write_data()

    def write_data(self):
        for name in ("routes", "services", "trips"):
            getattr(self, name).to_csv(self.folder / f"{name}.csv", index=False)

    def test_repeated_trips_and_quotes_have_independent_denominators(self):
        o = self.optimizer
        self.assertTrue(o.load_data(), o.error)
        self.assertEqual((len(o.analysis_df), len(o.trip_df)), (5, 3))
        perf = o.get_company_performance_analysis()
        self.assertEqual(perf.loc[1, "Avg_Delay"], -5)
        self.assertEqual(perf.loc[1, "Avg_Duration"], 55)
        self.assertEqual(perf.loc[2, "Avg_Delay"], 30)
        self.assertEqual(perf.loc[3, "Trip_Count"], 0)
        self.assertTrue(pd.isna(perf.loc[3, "Avg_Delay"]))
        self.assertEqual(perf.loc[1, "Avg_Cost"], 106.67)
        self.assertListEqual(o.trip_df["Company Name"].tolist(), ["Alpha", "Alpha", "Beta"])
        choices = o.get_route_optimization_recommendations()
        gaps = choices["savings_opportunities"]
        self.assertEqual(len(gaps), 1)
        row = gaps.iloc[0]
        self.assertEqual((row["Route ID"], row["Service Level"]), (1, "Basic"))
        self.assertEqual((row["Potential_Savings"], row["Savings_Percentage"]), (20, 20))
        lowest = choices["cheapest_options"]
        self.assertEqual(set(lowest.loc[lowest["Route ID"] == 2, "Company ID"]), {1, 3})

    def test_service_filter_never_assigns_a_service_to_trips(self):
        o = self.optimizer
        self.assertTrue(o.load_data(), o.error)
        express = o.analysis_df[o.analysis_df["Service Level"] == "Express"]
        perf = o.get_company_performance_analysis(offers=express)
        self.assertEqual(perf.loc[1, "Avg_Cost"], 200)
        self.assertEqual(perf.loc[2, "Trip_Count"], 1)
        self.assertTrue(pd.isna(perf.loc[2, "Avg_Cost"]))
        self.assertEqual(o.get_cost_analysis_by_service_level(express).loc["Express", "count"], 1)
        empty_offers, empty_trips = express.iloc[:0], o.trip_df.iloc[:0]
        for rows in (express, empty_offers):
            gaps = o.get_route_optimization_recommendations(rows)["savings_opportunities"]
            self.assertTrue(gaps.empty)
            self.assertIn("Potential_Savings", gaps)
        self.assertTrue(o.get_company_performance_analysis(empty_offers, empty_trips).empty)
        self.assertNotIn("nan", o.generate_optimization_report(empty_offers, empty_trips).lower())
        self.assertNotIn("nan", o.generate_optimization_report(express, empty_trips).lower())

    def test_bad_input_fails_without_retaining_previous_results(self):
        o = self.optimizer
        cases = [
            ("routes", self.routes.drop(columns="Route ID")),
            ("routes", pd.concat([self.routes, self.routes])),
            ("routes", self.routes.assign(**{"Distance btw": -1})),
            ("routes", self.routes.assign(Destination="  a  ")),
            ("routes", self.routes.assign(**{"Route ID": [1, 2**63]})),
            ("services", pd.concat([self.services, self.services])),
            ("services", self.services.assign(**{"Route ID": 99})),
            ("services", self.services.assign(**{"Cost per km ($)": float("inf")})),
            ("services", self.services.assign(**{"Service Level": "  "})),
            ("services", self.services.assign(**{"Company Name": ["A", "B", "C", "A", "D"]})),
            ("trips", self.trips.assign(**{"Route ID": 2})),  # No Beta offer on route 2
            ("trips", self.trips.assign(**{"Company ID": 1.5})),
            ("trips", self.trips.assign(Delays="unknown")),
            ("trips", self.trips.assign(Delays=1)),
            ("trips", self.trips.assign(**{"Depart DateTime": "invalid"})),
        ]
        for name, invalid in cases:
            with self.subTest(file=name, columns=invalid.columns.tolist()):
                self.write_data()
                self.assertTrue(o.load_data(), o.error)
                self.assertIsNone(o.error)
                invalid.to_csv(self.folder / f"{name}.csv", index=False)
                self.assertFalse(o.load_data())
                self.assertTrue(o.error)
                for frame in (o.routes_df, o.service_df, o.trip_df, o.analysis_df):
                    self.assertIsNone(frame)
                with self.assertRaises(ValueError):
                    o.generate_optimization_report()
        (self.folder / "trips.csv").unlink()
        self.assertFalse(o.load_data())
        self.assertIn("trips.csv", o.error)

    def test_duplicate_headers_and_wrong_width_rows_are_rejected(self):
        path = self.folder / "services.csv"
        header, *rows = path.read_text(encoding="utf-8").splitlines()
        cases = {
            "duplicate": [header + ", Cost per km ($) ", *(row + ",9" for row in rows)],
            "too wide": [header, *("extra," + row for row in rows)],
            "too narrow": [header, *rows[:-1], rows[-1].rsplit(",", 1)[0]],
        }
        for name, lines in cases.items():
            with self.subTest(name=name):
                path.write_text("\n".join(lines), encoding="utf-8")
                self.assertFalse(self.optimizer.load_data())
                self.assertIn("services.csv", self.optimizer.error)

    def test_literal_na_names_whitespace_and_exact_ids(self):
        self.routes["Origin"] = ["NA", "  NA "]
        self.services["Company Name"] = ["Alpha", "Alpha", "Beta", "Alpha", "NA"]
        self.routes["Destination"] = "City, State"
        self.routes["Route ID"] = [" 1 ", str(2**63 - 1)]
        self.services["Route ID"] = ["1", "1", "1", str(2**63 - 1), str(2**63 - 1)]
        self.write_data()
        self.assertTrue(self.optimizer.load_data(), self.optimizer.error)
        self.assertEqual(set(self.optimizer.trip_df["Origin"]), {"NA"})
        self.assertIn("NA", set(self.optimizer.analysis_df["Company Name"]))
        self.assertEqual(set(self.optimizer.trip_df["Destination"]), {"City, State"})
        self.assertEqual(set(self.optimizer.analysis_df["Route ID"]), {1, 2**63 - 1})

    def test_quotes_round_half_up_before_comparison_and_must_remain_positive(self):
        self.routes.loc[0, "Distance btw"] = 1
        self.services["Cost per km ($)"] = ["0.005", "1.005", "0.20", "0.1", "0.1"]
        self.write_data()
        self.assertTrue(self.optimizer.load_data(), self.optimizer.error)
        self.assertEqual(self.optimizer.analysis_df["Total_Cost"].iloc[:3].tolist(), [0.01, 1.01, 0.2])
        self.assertIn("difference $0.19 (95.0%)", self.optimizer.generate_optimization_report())
        self.services.loc[0, "Cost per km ($)"] = "0.00499999999999999999"
        self.write_data()
        self.assertFalse(self.optimizer.load_data())

    def test_no_trip_history_preserves_the_quote_catalog(self):
        self.trips.iloc[:0].to_csv(self.folder / "trips.csv", index=False)
        self.assertTrue(self.optimizer.load_data(), self.optimizer.error)
        performance = self.optimizer.get_company_performance_analysis()
        self.assertEqual(performance["Offer_Count"].sum(), 5)
        self.assertEqual(performance["Trip_Count"].sum(), 0)
        self.assertTrue(performance["Avg_Delay"].isna().all())
        report = self.optimizer.generate_optimization_report()
        self.assertIn("Average delay: N/A", report)
        self.assertIn("difference $20.00 (20.0%)", report)
