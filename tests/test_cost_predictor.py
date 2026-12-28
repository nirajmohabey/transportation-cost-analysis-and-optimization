"""Regression tests for the five-input offer estimator and grouped evaluation."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.analyzer import TransportationCostOptimizer
from src.cost_predictor import AdvancedCostPredictor

SAMPLE = {
    "Origin": "China",
    "Destination": "India",
    "Service Level": "Business Class",
    "Mode of Transportation": "Air",
    "Distance btw": 3000,
}


@pytest.fixture(scope="module")
def offers():
    optimizer = TransportationCostOptimizer()
    assert optimizer.load_data(), optimizer.error
    return optimizer.analysis_df


@pytest.fixture(scope="module")
def trained(offers, tmp_path_factory):
    predictor = AdvancedCostPredictor(tmp_path_factory.mktemp("predictor"))
    scores = predictor.train_models(offers)
    return predictor, scores


def test_split_keeps_reverse_directions_and_modes_together(trained, offers):
    model, _ = trained
    split = model.split_summary
    train = set(split["train_route_ids"])
    test = set(split["test_route_ids"])
    assert train.isdisjoint(test)
    assert train | test == set(offers["Route ID"])
    assert (split["train_rows"], split["test_rows"]) == (960, 240)
    assert (split["train_groups"], split["test_groups"]) == (8, 2)
    pairs = offers.apply(
        lambda row: tuple(sorted([row.Origin, row.Destination])), axis=1
    )
    assert set(pairs[offers["Route ID"].isin(train)]).isdisjoint(
        pairs[offers["Route ID"].isin(test)]
    )


def test_held_out_scores_and_five_input_prediction(trained, offers):
    model, scores = trained
    held_out = offers["Route ID"].isin(model.split_summary["test_route_ids"])
    mean = offers.loc[~held_out, "Total_Cost"].mean()
    errors = offers.loc[held_out, "Total_Cost"] - mean
    assert scores["baseline"]["mae"] == pytest.approx(errors.abs().mean())
    assert scores["baseline"]["rmse"] == pytest.approx(np.sqrt((errors**2).mean()))
    assert scores["service_rate"]["mae"] == pytest.approx(0)
    assert model.best_model == min(scores, key=lambda name: scores[name]["cv_mae"])
    assert model.predict_cost(dict(reversed(SAMPLE.items()))) == {
        "predicted_cost": pytest.approx(300),
        "features_used": 5,
        "model_used": "service_rate",
    }
    assert model.predict_cost(SAMPLE, "baseline")["predicted_cost"] == pytest.approx(
        mean
    )
    assert model.get_model_performance() == {k: v["r2"] for k, v in scores.items()}
    assert sum(model.get_feature_importance().values()) == pytest.approx(1)
    assert model.get_feature_importance("service_rate") == {}


def test_held_out_targets_and_forbidden_fields_cannot_influence_fit(trained, offers):
    fitted, original_scores = trained
    changed = offers.copy()
    held_out = changed["Route ID"].isin(fitted.split_summary["test_route_ids"])
    changed.loc[held_out, "Total_Cost"] *= 100
    changed["Cost per km ($)"] = np.nan
    changed["Company Name"] = changed.index.astype(str)
    changed["Company ID"] = changed["Total_Cost"]
    changed["Depart DateTime"] = pd.Timestamp("2026-01-01")
    changed["Potential_Savings"] = changed["Total_Cost"]
    changed.index = changed["Route ID"]

    fresh = AdvancedCostPredictor()
    assert list(fresh.prepare_features(changed)) == list(SAMPLE)
    changed_scores = fresh.train_models(changed)
    assert fitted.best_model == fresh.best_model
    for name, scores in original_scores.items():
        assert scores["cv_mae"] == changed_scores[name]["cv_mae"]
        assert scores["mae"] != changed_scores[name]["mae"]
        assert fitted.predict_cost(SAMPLE, name) == fresh.predict_cost(SAMPLE, name)


def test_each_cv_fold_relearns_rates_from_other_pairs():
    # Four training pairs after holdout, so every fold leaves one full pair out.
    rows = []
    for pair in range(5):
        for direction in range(2):
            city = f"City {pair}"
            rows.append(
                {
                    **SAMPLE,
                    "Origin": city if direction else "Hub",
                    "Destination": "Hub" if direction else city,
                    "Route ID": 2 * pair + direction + 1,
                    "Distance btw": 100,
                    "Total_Cost": (pair + 1) * 10,
                }
            )
    frame = pd.DataFrame(rows)
    model = AdvancedCostPredictor()
    scores = model.train_models(frame)
    train = frame["Route ID"].isin(model.split_summary["train_route_ids"])
    costs = frame.loc[train, "Total_Cost"].unique()
    errors = [abs(cost - costs[costs != cost].mean()) for cost in costs]
    assert scores["service_rate"]["cv_mae"] == pytest.approx(np.mean(errors))
    assert scores["service_rate"]["r2"] is None


def test_supports_new_locations_without_refitting_or_ignoring_the_service(trained):
    model, _ = trained
    request = {**SAMPLE, "Origin": "New origin", "Destination": "New destination"}
    for name in model.models:
        assert np.isfinite(model.predict_cost(request, name)["predicted_cost"])
    request["Service Level"] = "Economy Class"
    assert model.predict_cost(request)["predicted_cost"] == pytest.approx(150)


@pytest.mark.parametrize(
    "field, value",
    [
        ("Origin", " "),
        ("Origin", " INDIA "),
        ("Destination", None),
        ("Destination", 123),
        ("Distance btw", 0),
        ("Distance btw", -3),
        ("Distance btw", "3000"),
        ("Distance btw", True),
        ("Distance btw", np.nan),
        ("Distance btw", np.inf),
        ("Mode of Transportation", "Unlisted"),
        ("Service Level", "Unlisted"),
    ],
)
def test_rejects_invalid_prediction_fields(trained, field, value):
    with pytest.raises(ValueError, match=field):
        trained[0].predict_cost({**SAMPLE, field: value})


@pytest.mark.parametrize("price", [-1.0, np.nan, np.inf])
def test_never_quotes_an_invalid_model_result(trained, monkeypatch, price):
    predictor, _ = trained
    monkeypatch.setattr(predictor.models["baseline"], "predict", lambda _: [price])
    with pytest.raises(ValueError, match="invalid price"):
        predictor.predict_cost(SAMPLE, "baseline")


def test_requires_exact_fields_and_a_fitted_model(tmp_path, trained):
    untrained = AdvancedCostPredictor(tmp_path)
    with pytest.raises(RuntimeError, match="Train"):
        untrained.predict_cost(SAMPLE)
    with pytest.raises(RuntimeError, match="Train"):
        untrained.save_models()
    with pytest.raises(FileNotFoundError):
        untrained.load_trained_models()
    with pytest.raises(ValueError, match="Unknown model"):
        trained[0].predict_cost(SAMPLE, "missing")
    with pytest.raises(ValueError, match="exactly"):
        trained[0].predict_cost({**SAMPLE, "Total_Cost": 300})
    with pytest.raises(ValueError, match="exactly"):
        trained[0].predict_cost({"Distance btw": 3000})


@pytest.mark.parametrize(
    "field, value",
    [
        ("Route ID", 0),
        ("Route ID", 1.5),
        ("Route ID", np.nan),
        ("Route ID", " "),
        ("Total_Cost", -1),
        ("Total_Cost", True),
        ("Total_Cost", np.nan),
        ("Total_Cost", np.inf),
        ("Distance btw", 0),
        ("Service Level", ""),
    ],
)
def test_invalid_training_values_fail_early(offers, field, value):
    frame = offers.assign(**{field: value})
    if field == "Route ID":
        # Replace one ID only. The route still describes a consistent endpoint pair.
        frame[field] = offers[field].replace(1, value)
    with pytest.raises(ValueError, match=field):
        AdvancedCostPredictor().train_models(frame)


@pytest.mark.parametrize("field", ["Service Level", "Mode of Transportation"])
def test_does_not_report_scores_for_unsupported_holdout_inputs(trained, offers, field):
    test_ids = trained[0].split_summary["test_route_ids"]
    frame = offers.copy()
    frame.loc[frame["Route ID"].isin(test_ids), field] = "Test-only category"
    with pytest.raises(ValueError, match=field):
        AdvancedCostPredictor().train_models(frame)


def test_rejects_incomplete_ambiguous_or_unsplittable_training_data(offers):
    predictor = AdvancedCostPredictor()
    with pytest.raises(ValueError, match="3 distinct"):
        predictor.train_models(offers[offers["Route ID"] <= 4])
    with pytest.raises(ValueError, match="Route ID"):
        predictor.train_models(offers.assign(**{"Route ID": 1}))
    with pytest.raises(ValueError, match="Origin"):
        predictor.train_models(offers.drop(columns="Origin"))
    for column in ("Route ID", "Total_Cost"):
        with pytest.raises(ValueError, match=column):
            predictor.train_models(offers.drop(columns=column))
    with pytest.raises(ValueError, match="unique"):
        predictor.train_models(pd.concat([offers, offers], axis=1))
    with pytest.raises(ValueError, match="non-empty"):
        predictor.train_models(offers.iloc[:0])
    with pytest.raises(ValueError, match="target"):
        predictor.train_models(offers, target_col="Distance btw")


def test_route_comparison_uses_caller_distance_for_every_option(trained):
    model, _ = trained
    args = ("China", "India", ["Air", "Sea"], ["Business Class", "Economy Class"])
    result = model.optimize_route(*args, distance_km=500)
    assert result == model.optimize_route(*args, distance_km=500)
    assert len(result["all_options"]) == 4
    assert {option["Distance btw"] for option in result["all_options"]} == {500}
    assert result["best_option"]["predicted_cost"] == pytest.approx(25)
    assert result["cost_savings"] == pytest.approx(25)
    with pytest.raises(ValueError, match="mode and service"):
        model.optimize_route("China", "India", [], ["Business Class"], 500)


def test_explicit_save_restores_model_selection_features_and_scores(trained):
    model, _ = trained
    assert not list(model.model_dir.iterdir())
    path = model.save_models()
    assert path.is_file()
    restored = AdvancedCostPredictor(model.model_dir)
    restored.load_trained_models()
    assert restored.best_model == model.best_model
    assert restored.metrics == model.metrics
    assert restored.split_summary == model.split_summary
    assert restored.get_feature_importance() == model.get_feature_importance()
    for name in ("best", *model.models):
        assert restored.predict_cost(SAMPLE, name) == model.predict_cost(SAMPLE, name)
    with pytest.raises(ValueError, match="Service Level"):
        restored.predict_cost({**SAMPLE, "Service Level": "Unlisted"})


@pytest.mark.parametrize(
    "bundle",
    [None, {"features": ("Company ID",)}, {"features": tuple(SAMPLE)}],
)
def test_incompatible_local_bundle_is_rejected(tmp_path, bundle):
    joblib.dump(bundle, tmp_path / "predictor.joblib")
    with pytest.raises(ValueError, match="Incompatible"):
        AdvancedCostPredictor(tmp_path).load_trained_models()
