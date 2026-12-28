"""Check the public commands and the local monitoring helper."""

import subprocess
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

import main
from src import data_generation
from src.analyzer import TransportationCostOptimizer
from src.real_time_monitor import RealTimeMonitor

ROOT = Path(__file__).resolve().parents[1]


def test_batch_from_other_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=150,
    )
    assert result.returncode == 0, result.stderr
    assert "Selected by training cross-validation MAE: service_rate" in result.stdout
    assert "Business Class: $300.00" in result.stdout
    reports = tmp_path / "output" / "reports"
    assert "Recorded trips: 40" in (reports / "analysis_report.txt").read_text(encoding="utf-8")
    summary = (reports / "executive_insights_report.txt").read_text(encoding="utf-8")
    assert "25 of 40 trips" in summary
    charts = list((tmp_path / "output" / "visualizations").glob("*.png"))
    assert len(charts) == 13
    assert "Created 13 charts" in result.stdout


def test_batch_and_dashboard_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        main, "TransportationCostOptimizer", lambda: TransportationCostOptimizer(tmp_path)
    )
    assert main.main(["--basic"]) == 1
    assert "routes.csv" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()
    calls = []

    def run(argv, check):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 7)

    monkeypatch.setattr(subprocess, "run", run)
    for alias in ("--frontend", "--dashboard"):
        assert main.main([alias]) == 7
        assert calls[-1] == [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py")]


def test_ml_demo_respects_the_actual_service_catalog(capsys):
    optimizer = TransportationCostOptimizer()
    assert optimizer.load_data()
    offers = optimizer.analysis_df
    offers = offers.loc[offers["Service Level"].eq("Economy Class")].copy()
    offers["Mode of Transportation"] = "Road"
    offers["Service Level"] = "Ground"
    optimizer.analysis_df = offers
    main.run_ml_analysis(optimizer)
    assert "by Road, Ground:" in capsys.readouterr().out


def test_batch_does_not_report_success_when_output_is_unwritable(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").write_text("existing file")
    assert main.main(["--basic"]) == 1
    console = capsys.readouterr()
    assert "Analysis failed" in console.err and "Reports written" not in console.out
    assert (tmp_path / "output").read_text() == "existing file"


def test_sample_generation_is_separate_and_reproducible(tmp_path):
    first = data_generation.main(tmp_path, seed=19)
    second = data_generation.main(tmp_path / "repeat", seed=19)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)
    optimizer = TransportationCostOptimizer(tmp_path)
    assert optimizer.load_data(), optimizer.error
    assert len(optimizer.analysis_df) == 1200 and len(optimizer.trip_df) == 40
    routes = optimizer.routes_df
    assert routes.groupby(["Origin", "Destination"])["Distance btw"].nunique().max() == 2
    with pytest.raises(ValueError, match="separate output"):
        data_generation.main(ROOT / "data")


def test_local_monitor_alerts_and_retention(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "monitor.json"
    config.write_text('{"thresholds": {"delay_threshold_minutes": 31}}')
    monitor = RealTimeMonitor(config)
    assert monitor.thresholds["delay_threshold_minutes"] == 31
    assert not monitor.notification_settings["email_enabled"]
    assert not monitor.notification_settings["slack_enabled"]
    monitor._check_system_health(pd.DataFrame())
    monitor._check_system_health(pd.DataFrame({"Date": ["2020-01-01T12:00:00Z"]}))
    monitor._check_performance_thresholds(pd.DataFrame({"Delays": [65, 10]}))
    monitor._update_metrics_history(pd.DataFrame({"Total_Cost": [0], "Delays": [50]}))
    monitor._check_cost_anomalies(pd.DataFrame({"Total_Cost": [5]}))
    monitor.metrics_history["delay_timestamps"][0] = datetime.now() - timedelta(days=3)
    monitor._update_metrics_history(pd.DataFrame({"Delays": [1, -3]}))
    assert monitor.get_current_status()["metrics_history"]["delay_trend"] == [-1]
    assert monitor.get_alerts_summary()["alerts_by_metric"] == {
        "data_source_error": 1,
        "data_freshness": 1,
        "delay_threshold": 1,
        "extreme_delay": 1,
    }
    assert not (tmp_path / "logs").exists()


def test_monitor_stops_without_waiting_for_poll_interval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monitor = RealTimeMonitor()
    with pytest.raises(ValueError):
        monitor.start_monitoring(lambda: pd.DataFrame(), interval=0)
    polled = threading.Event()

    def source():
        polled.set()
        return pd.DataFrame({"Delays": [5, 7]})

    monitor.start_monitoring(source, interval=10)
    try:
        assert polled.wait(3)
    finally:
        monitor.stop_monitoring()
    assert not monitor.monitor_thread.is_alive()
    assert monitor.get_current_status()["metrics_history"]["delay_trend"] == [6]
