"""Run local transportation analysis, model evaluation or the Streamlit app."""

import argparse
import subprocess
import sys
from pathlib import Path

from src.analyzer import TransportationCostOptimizer


def run_basic_analysis(optimizer):
    from src.visualizer import TransportationVisualizer

    report = optimizer.generate_optimization_report()
    print(report)
    reports = Path("output/reports")
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / "analysis_report.txt"
    report_path.write_text(report, encoding="utf-8")
    visualizer = TransportationVisualizer()
    data = (
        optimizer.analysis_df,
        optimizer.get_route_optimization_recommendations(),
        optimizer.get_company_performance_analysis(),
        optimizer.trip_df,
    )
    files = visualizer.generate_all_visualizations(*data)
    insights = visualizer.generate_insights_report(*data)
    print(f"Reports written to {report_path} and {insights}")
    print(f"Created {len(files)} charts in output/visualizations/")


def run_ml_analysis(optimizer):
    from src.cost_predictor import FEATURES, AdvancedCostPredictor

    predictor = AdvancedCostPredictor()
    scores = predictor.train_models(optimizer.analysis_df)
    split = predictor.split_summary
    print(
        f"Training on {split['train_rows']} quotes from {split['train_groups']} country pairs. "
        f"Testing on {split['test_rows']} quotes from {split['test_groups']} other pairs."
    )
    print(f"Selected by training cross-validation MAE: {predictor.best_model}")
    for name, score in scores.items():
        r2 = f"{score['r2']:.4f}" if score["r2"] is not None else "undefined"
        print(
            f"{name}: training CV MAE = ${score['cv_mae']:.2f}, "
            f"held-out MAE = ${score['mae']:.2f}, RMSE = ${score['rmse']:.2f}, R2 = {r2}"
        )
    features = {
        "Origin": "China",
        "Destination": "India",
        "Service Level": "Business Class",
        "Mode of Transportation": "Air",
        "Distance btw": 3000,
    }
    catalog = optimizer.analysis_df
    training = catalog.loc[catalog["Route ID"].isin(split["train_route_ids"])]
    if not (
        training["Service Level"].eq(features["Service Level"])
        & training["Mode of Transportation"].eq(features["Mode of Transportation"])
    ).any():
        features = training[list(FEATURES)].iloc[0].to_dict()
    prediction = predictor.predict_cost(features)
    print(
        f"Example quote for {features['Distance btw']:,g} km by "
        f"{features['Mode of Transportation']}, {features['Service Level']}: "
        f"${prediction['predicted_cost']:.2f}"
    )


def start_dashboard():
    app = Path(__file__).resolve().with_name("app.py")
    return subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app)], check=False
    ).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basic", action="store_true", help="Write reports and charts")
    parser.add_argument("--ml", action="store_true", help="Evaluate cost models")
    parser.add_argument("--all", action="store_true", help="Run both batch analyses (default)")
    parser.add_argument("--dashboard", "--frontend", action="store_true", help="Start Streamlit")
    args = parser.parse_args(argv)
    run_all = args.all or not (args.basic or args.ml or args.dashboard)
    try:
        if run_all or args.basic or args.ml:
            optimizer = TransportationCostOptimizer()
            if not optimizer.load_data():
                print(f"Could not load transportation data. {optimizer.error}", file=sys.stderr)
                return 1
            if run_all or args.basic:
                run_basic_analysis(optimizer)
            if run_all or args.ml:
                run_ml_analysis(optimizer)
        if args.dashboard:
            return start_dashboard()
    except ImportError as exc:
        print(f"{exc}. Install the dependencies in requirements.txt.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Analysis failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
