"""Exercise the Streamlit entry point as well as the source filters."""

import csv
from decimal import Decimal
from itertools import product
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import filter_data
from src.analyzer import TransportationCostOptimizer

ROOT = Path(__file__).resolve().parents[1]


def metrics(app):
    assert not app.exception
    assert not app.error
    return {item.label: item.value for item in app.metric}


def test_dashboard_starts_and_filters_real_trips():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert metrics(app)["Quoted routes"] == "40"
    assert metrics(app)["Quotes"] == "1,200"
    assert metrics(app)["Trips"] == "40"
    assert len(app.get("download_button")) == 3
    app.selectbox(key="view").select("Company Performance")
    app.selectbox(key="company").select(1).run()
    assert metrics(app)["Trips"] == "2"
    assert metrics(app)["Mean delay"] == "+44.50 min"
    assert metrics(app)["Quotes"] == "120"
    app.selectbox(key="service").select("Business Class").run()
    assert metrics(app)["Quotes"] == "40"
    assert metrics(app)["Trips"] == "2"
    assert metrics(app)["Mean delay"] == "+44.50 min"
    assert app.dataframe[0].value["Trip_Count"].tolist() == [2]
    app.selectbox(key="mode").select("Air").run()
    assert metrics(app)["Quotes"] == "20"
    for name in ("Route Optimization", "Savings Opportunities", "Cost Analysis"):
        app.selectbox(key="view").select(name).run()
        assert metrics(app)["Quoted routes"] == "20"
        assert not app.warning
        if name == "Savings Opportunities":
            assert app.info
    app.button(key="reset").click().run()
    app.selectbox(key="view").select("Route Optimization").run()
    assert metrics(app)["Quotes"] == "1,200"
    assert metrics(app)["Trips"] == "40"


def test_all_132_filter_combinations_against_raw_records():
    def rows(name):
        with (ROOT / "data" / name).open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))

    routes = {r["Route ID"]: r for r in rows("routes.csv")}
    services, raw_trips = rows("services.csv"), rows("trips.csv")
    opt = TransportationCostOptimizer()
    assert opt.load_data(), opt.error
    levels = {s["Service Level"] for s in services}
    modes = {r["Mode of Transportation"] for r in routes.values()}
    carriers = {int(s["Company ID"]) for s in services}
    assert (len(levels) + 1) * (len(modes) + 1) * (len(carriers) + 1) == 132
    for level, mode, company in product([None, *levels], [None, *modes], [None, *carriers]):

        def matches(row):
            route = routes[row["Route ID"]]
            return (mode is None or route["Mode of Transportation"] == mode) and (
                company is None or int(row["Company ID"]) == company
            )

        expected = [
            s for s in services if matches(s) and (not level or s["Service Level"] == level)
        ]
        expected_trips = [t for t in raw_trips if matches(t)]
        offers, trips = filter_data(opt.analysis_df, opt.trip_df, level, mode, company)
        prices = [
            Decimal(routes[s["Route ID"]]["Distance btw"]) * Decimal(s["Cost per km ($)"])
            for s in expected
        ]
        assert sorted(Decimal(str(v)) for v in offers["Total_Cost"]) == sorted(prices)
        assert set(offers["Route ID"]) == {int(s["Route ID"]) for s in expected}
        assert sorted(zip(trips["Route ID"], trips["Company ID"], trips["Delays"])) == sorted(
            (int(t["Route ID"]), int(t["Company ID"]), int(t["Delays"])) for t in expected_trips
        )
        report = opt.generate_optimization_report(offers, trips)
        assert f"Service offers: {len(expected)}\n" in report
        assert f"Recorded trips: {len(expected_trips)}\n" in report
        if expected_trips:
            avg = sum(int(t["Delays"]) for t in expected_trips) / len(expected_trips)
            assert f"Average delay: {avg:.2f} min" in report
        else:
            assert "Average delay: N/A" in report


def test_sparse_catalog_reload_missing_files_and_distinct_service_names(tmp_path):
    app = AppTest.from_string(
        f"from app import main\nmain({str(tmp_path)!r})", default_timeout=45
    ).run()
    assert app.error and not app.exception
    assert not app.get("download_button")
    (tmp_path / "routes.csv").write_text(
        "Route ID,Origin,Destination,Distance btw,Mode of Transportation\n"
        "1,A,B,100,Air\n2,B,C,50,Sea\n"
    )
    (tmp_path / "services.csv").write_text(
        "Route ID,Company ID,Company Name,Service Level,Cost per km ($)\n"
        "1,1,A,First_Class,1\n1,2,B,First Class,2\n2,2,B,First Class,1\n1,3,C,First Class,1.5\n"
    )
    (tmp_path / "trips.csv").write_text(
        "Route ID,Company ID,Depart DateTime,Reach DateTime,Estimated Time,Delays\n"
        "1,1,2024-01-01 10:00:00,2024-01-01 11:00:00,45,15\n"
    )
    app.button[0].click().run()
    assert metrics(app)["Quotes"] == "4"
    app.selectbox(key="view").select("Savings Opportunities").run()
    assert len(app.dataframe[0].value) == 1
    assert app.dataframe[0].value["Difference ($)"].item() == 50
    app.selectbox(key="service").select("First Class").run()
    assert metrics(app)["Quotes"] == "3"
    app.selectbox(key="view").select("Company Performance")
    app.selectbox(key="company").select(1).run()
    assert metrics(app)["Quotes"] == "0"
    assert metrics(app)["Trips"] == "1"
    assert metrics(app)["Mean quote"] == "—"
    assert len(app.get("download_button")) == 2
    app.selectbox(key="mode").select("Sea").run()
    assert metrics(app)["Trips"] == "0"
    assert metrics(app)["Mean delay"] == "—"
    assert not app.get("download_button")
    app.selectbox(key="company").select(2).run()
    assert metrics(app)["Quotes"] == "1"
    assert metrics(app)["Trips"] == "0"
    assert len(app.get("download_button")) == 2
    (tmp_path / "services.csv").write_text("bad header\n")
    app.run()
    assert app.error and not app.exception and not app.get("download_button")
