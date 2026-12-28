from pathlib import Path
from unittest.mock import patch

import pandas as pd
import plotly.graph_objects as go
import pytest
from PIL import Image

from src.advanced_visualizer import AdvancedVisualizer
from src.analyzer import TransportationCostOptimizer


@pytest.fixture
def data():
    optimizer = TransportationCostOptimizer()
    assert optimizer.load_data(), optimizer.error
    return optimizer.analysis_df, optimizer.trip_df


def test_complete_advanced_export(tmp_path, data):
    paths = AdvancedVisualizer(tmp_path).generate_all_advanced_visualizations(*data)
    files = {Path(path) for path in paths}
    assert files == set(tmp_path.iterdir())
    assert len(paths) == len(files) == 9
    for path in files:
        if path.suffix == ".png":
            with Image.open(path) as image:
                assert image.format == "PNG"
                assert image.convert("L").getextrema()[0] < 100
        elif path.suffix == ".html":
            assert "</html>" in path.read_text(encoding="utf-8").lower()

    html = (tmp_path / "geographic_cost_map.html").read_text(encoding="utf-8")
    assert html.count("L.polyline(") == 10  # one line per pair, both directions
    assert html.count("L.circleMarker(") == 5
    assert html.count("16 routes") == 5
    assert html.count("480 offers") == 5
    metrics = pd.read_csv(tmp_path / "network_metrics.csv")
    assert len(metrics) == 5
    assert metrics["Outbound_Routes"].sum() == 40
    assert metrics["Inbound_Routes"].sum() == 40


def test_flow_and_dashboard_use_trip_records_including_repeat_trips(tmp_path, data):
    offers, trips = data
    trips = pd.concat([trips, trips.iloc[:1]], ignore_index=True)
    visualizer = AdvancedVisualizer(tmp_path)
    with patch.object(go.Figure, "write_html", autospec=True) as save:
        visualizer.create_route_flow_diagram(trips)
        trace = save.call_args.args[0].data[0]
        assert trace.type == "sankey"
        assert set(trace.link.source).isdisjoint(trace.link.target)
        assert sum(trace.link.value) == 41
        assert max(trace.link.value) == 3
        visualizer.create_interactive_dashboard(offers, trips)
        traces = save.call_args.args[0].data
        delays = next(t for t in traces if t.type == "histogram")
        assert list(delays.x) == trips["Delays"].tolist()
        performance = next(t for t in traces if t.name == "Mean delay")
        assert performance.y[0] == pytest.approx(44.5)
        distribution = next(t for t in traces if t.type == "pie")
        assert dict(zip(distribution.labels, distribution.values)) == {
            "First_Class": 400,
            "Economy Class": 400,
            "Business Class": 400,
        }
        assert sum(len(t.y) for t in traces if t.type == "box") == 1200


def test_surface_and_heatmap_use_grouped_labels_and_mean_quotes(tmp_path, data):
    offers, _ = data
    # Different average prices for opposite directions expose an axis swap.
    selected = offers[offers["Route ID"].isin([1, 2])].copy()
    selected.loc[selected["Route ID"] == 2, "Total_Cost"] = 11.0
    visualizer = AdvancedVisualizer(tmp_path)
    with patch.object(go.Figure, "write_html", autospec=True) as save:
        visualizer.create_cost_surface_plot(selected)
        surface = save.call_args.args[0].data[0]
        assert surface.z[0][1] == pytest.approx(149.7)
        assert surface.z[1][0] == pytest.approx(11.0)
        assert pd.isna(surface.z[0][0]) and pd.isna(surface.z[1][1])
        markers = save.call_args.args[0].data[1]
        assert list(markers.text) == ["United States → China", "China → United States"]
        assert list(markers.z) == pytest.approx([149.7, 11.0])
        visualizer.create_3d_cost_heatmap(selected)
        traces = save.call_args.args[0].data
        destinations = next(t for t in traces if t.name == "Destinations")
        assert list(destinations.text) == ["China", "United States"]
        assert list(destinations.z) == pytest.approx([149.7, 11.0])


def test_no_trips_means_no_invented_flow_or_delay(tmp_path, data):
    offers, trips = data
    visualizer = AdvancedVisualizer(tmp_path)
    with patch.object(go.Figure, "write_html", autospec=True) as save:
        visualizer.create_route_flow_diagram(trips.iloc[:0])
        assert not save.call_args.args[0].data
        visualizer.create_interactive_dashboard(offers, trips.iloc[:0])
        traces = save.call_args.args[0].data
        assert all(t.type != "histogram" and t.name != "Mean delay" for t in traces)


def test_geographic_labels_are_aligned_and_unknown_countries_are_reported(
    tmp_path, data
):
    offers, _ = data
    visualizer = AdvancedVisualizer(tmp_path)
    with patch.object(go.Figure, "write_html", autospec=True) as save:
        visualizer.create_cost_geographic_heatmap(offers)
        for trace in save.call_args.args[0].data:
            means = offers.groupby(trace.name)["Total_Cost"].mean()
            assert list(trace.text) == means.index.tolist()
            assert list(trace.marker.color) == pytest.approx(means.tolist())
    with pytest.raises(ValueError, match="Missing map coordinates"):
        visualizer.create_geographic_cost_map(offers.assign(Origin="Unknown"))


def test_advanced_export_propagates_failures(tmp_path, data):
    visualizer = AdvancedVisualizer(tmp_path)
    with (
        patch.object(go.Figure, "write_html", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        visualizer.generate_all_advanced_visualizations(*data)


def test_zero_quotes_have_no_relative_heat_scale(tmp_path, data):
    offers, _ = data
    path = AdvancedVisualizer(tmp_path).create_geographic_cost_map(
        offers.assign(Total_Cost=0.0)
    )
    page = Path(path).read_text(encoding="utf-8")
    assert "Mean quote $0.00" in page
    assert "Relative mean quote" not in page
