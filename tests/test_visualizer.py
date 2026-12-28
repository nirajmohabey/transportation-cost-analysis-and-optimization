from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from matplotlib.figure import Figure
from PIL import Image

from src.analyzer import TransportationCostOptimizer
from src.visualizer import TransportationVisualizer


@pytest.fixture
def bundled():
    optimizer = TransportationCostOptimizer(Path(__file__).parents[1] / "data")
    assert optimizer.load_data()
    return (
        optimizer.analysis_df,
        optimizer.get_route_optimization_recommendations(),
        optimizer.get_company_performance_analysis(),
        optimizer.trip_df,
    )


def test_bundled_outputs_are_real_and_account_for_each_trip_once(tmp_path, bundled):
    charts, reports = tmp_path / "charts", tmp_path / "reports"
    visualizer = TransportationVisualizer(charts, reports)
    offers, recommendations, performance, trips = bundled
    snapshots = [df.copy() for df in (offers, performance, trips)]
    paths = [Path(p) for p in visualizer.generate_all_visualizations(*bundled)]

    assert len(set(paths)) == len(paths) == 13
    assert set(paths) == set(charts.glob("*.png"))
    assert all("savings" not in path.name for path in paths)
    for path in paths:
        with Image.open(path) as image:
            assert image.format == "PNG"
            image.load()
            assert image.convert("L").getextrema()[0] < 100

    report = Path(visualizer.generate_insights_report(*bundled))
    assert report == reports / "executive_insights_report.txt"
    content = report.read_text(encoding="utf-8")
    assert "1,200 offers" in content and "40 routes" in content
    assert "$246.66" in content
    assert "25 of 40 trips" in content and "62.5%" in content
    assert "-3.6 minutes" in content
    assert "No positive" in content
    assert "annual" not in content.lower()
    assert "66.7%" not in content
    assert recommendations["savings_opportunities"].empty
    for before, after in zip(snapshots, (offers, performance, trips)):
        pd.testing.assert_frame_equal(before, after)


def test_delays_use_actual_carriers_and_routes_stay_distinct(tmp_path, bundled):
    visualizer = TransportationVisualizer(tmp_path)
    offers, _, _, trips = bundled
    with patch.object(Figure, "savefig", autospec=True) as save:
        visualizer.create_company_delays(trips)
        delay_axis = save.call_args.args[0].axes[0]
        assert delay_axis.patches[0].get_height() == pytest.approx(44.5)
        assert len(delay_axis.patches) == 10

        # Two routes share endpoints but differ in mode.
        visualizer.create_expensive_routes(offers[offers["Route ID"].isin([1, 21])])
        route_axis = save.call_args.args[0].axes[0]
        labels = [label.get_text() for label in route_axis.get_yticklabels()]
        assert len(labels) == 2
        assert any("Air" in label for label in labels)
        assert any("Sea" in label for label in labels)
        visualizer.create_expensive_routes(offers)
        assert len(save.call_args.args[0].axes[0].patches) == 12  # tie at cutoff


def test_single_gap_and_rerun_without_comparable_quotes(tmp_path):
    offers = pd.DataFrame(
        {
            "Route ID": [7, 7],
            "Origin": ["A", "A"],
            "Destination": ["B", "B"],
            "Mode of Transportation": ["Rail", "Rail"],
            "Distance btw": [100, 100],
            "Company ID": [1, 2],
            "Company Name": ["Red", "Blue"],
            "Service Level": ["Standard", "Standard"],
            "Cost per km ($)": [0.75, 1.0],
            "Total_Cost": [75, 100],
        }
    )
    gaps = offers.iloc[:1].assign(
        Min_Cost=75, Max_Cost=100, Potential_Savings=25, Savings_Percentage=25
    )
    performance = pd.DataFrame(
        {
            "Company ID": [1, 2],
            "Company Name": ["Red", "Blue"],
            "Trip_Count": [1, 0],
            "Avg_Cost": [75, 100],
            "Avg_Delay": [5.0, None],
        }
    ).set_index("Company ID")
    trips = pd.DataFrame({"Company ID": [1], "Delays": [5], "Actual_Duration": [90]})
    recommendations = {"savings_opportunities": gaps}
    visualizer = TransportationVisualizer(tmp_path, tmp_path)
    args = offers, recommendations, performance, trips
    paths = visualizer.generate_all_visualizations(*args)
    assert len(paths) == 15
    assert "Cost_Range" not in gaps
    report = Path(visualizer.generate_insights_report(*args))
    content = report.read_text(encoding="utf-8")
    assert "$25.00" in content and "25.0%" in content and "Standard" in content
    assert "First Class" not in content and "Economy" not in content
    assert "nan" not in content.lower()

    # A run with only the Red offer must not report the previous gap.
    recommendations["savings_opportunities"] = gaps.iloc[:0]
    with patch.object(Figure, "savefig", autospec=True):
        paths = visualizer.generate_all_visualizations(
            offers.iloc[:1], recommendations, performance.iloc[:1], trips
        )
    assert all("savings" not in Path(path).name for path in paths)


def test_no_trips_skips_delay_charts_and_reports_missing_metrics(tmp_path, bundled):
    visualizer = TransportationVisualizer(tmp_path, tmp_path)
    offers, recommendations, performance, trips = bundled
    args = offers, recommendations, performance.assign(Trip_Count=0), trips.iloc[:0]
    with patch.object(Figure, "savefig", autospec=True):
        paths = visualizer.generate_all_visualizations(*args)
    assert len(paths) == 10
    assert all("delay" not in Path(path).name for path in paths)
    content = Path(visualizer.generate_insights_report(*args)).read_text(
        encoding="utf-8"
    )
    assert "No observed trips" in content and "nan" not in content.lower()


def test_disjoint_carriers_are_not_paired(tmp_path):
    optimizer = TransportationCostOptimizer()
    assert optimizer.load_data(), optimizer.error
    offers = optimizer.analysis_df[optimizer.analysis_df["Company ID"] == 1]
    trips = optimizer.trip_df[optimizer.trip_df["Company ID"] == 2]
    with patch.object(Figure, "savefig", autospec=True):
        paths = TransportationVisualizer(tmp_path).generate_all_visualizations(
            offers,
            optimizer.get_route_optimization_recommendations(offers),
            optimizer.get_company_performance_analysis(offers, trips),
            trips,
        )
    names = {Path(path).name for path in paths}
    assert {"company_costs.png", "company_delays.png"} <= names
    assert "cost_vs_delay.png" not in names


def test_distinct_service_labels_survive_rendering_and_reporting(tmp_path, bundled):
    offers, recommendations, performance, trips = bundled
    offers = offers.iloc[:2].copy()
    offers["Service Level"] = ["First_Class", "First Class"]
    visualizer = TransportationVisualizer(tmp_path, tmp_path)
    with patch.object(Figure, "savefig", autospec=True) as save:
        visualizer.create_service_level_costs(offers)
        axis = save.call_args.args[0].axes[0]
        assert {label.get_text() for label in axis.get_xticklabels()} == {
            "First Class",
            "First_Class",
        }
    report = visualizer.generate_insights_report(
        offers, recommendations, performance, trips
    )
    content = Path(report).read_text(encoding="utf-8")
    assert "First_Class" in content and "First Class" in content


def test_image_write_failure_reaches_caller(tmp_path, bundled):
    visualizer = TransportationVisualizer(tmp_path)
    with (
        patch.object(Figure, "savefig", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        visualizer.generate_all_visualizations(*bundled)
