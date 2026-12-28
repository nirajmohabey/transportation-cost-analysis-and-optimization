"""Estimate offer prices from the five fields a customer knows before a quote.

The bundled synthetic offers use one fixed price per km for each service. With
a quoted rate, distance times rate gives the exact cost and no model is needed.
"""

from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORIES = ("Origin", "Destination", "Service Level", "Mode of Transportation")
FEATURES = (*CATEGORIES, "Distance btw")


class _ServiceRateRegressor(RegressorMixin, BaseEstimator):
    """Learn the mean price per km for each service from the fit partition only."""

    def fit(self, X, y):
        rates = y / X["Distance btw"]
        self.rates_ = rates.groupby(X["Service Level"], observed=True).mean()
        # A validation fold can contain a service missing from its training fold.
        self.fallback_ = rates.mean()
        return self

    def predict(self, X):
        rates = X["Service Level"].map(self.rates_).fillna(self.fallback_)
        return (rates * X["Distance btw"]).to_numpy()


def _candidates() -> dict:
    encoder = ColumnTransformer(
        [
            ("categories", OneHotEncoder(handle_unknown="ignore"), list(CATEGORIES)),
            ("distance", "passthrough", ["Distance btw"]),
        ],
        verbose_feature_names_out=False,
    )
    forest = RandomForestRegressor(n_estimators=40, random_state=42)
    return {
        "baseline": DummyRegressor(strategy="mean"),
        "service_rate": _ServiceRateRegressor(),
        "random_forest": Pipeline([("encode", encoder), ("model", forest)]),
    }


def _numeric(values: pd.Series) -> pd.Series:
    if (
        values.dtype.kind not in "iuf"
        or values.isna().any()
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{values.name} must contain finite numbers")
    return values.astype(float)


def _route_groups(X: pd.DataFrame, ids: pd.Series) -> np.ndarray:
    """Keep each route ID, its reverse, and other modes on that pair together."""
    numeric_ids = _numeric(ids)
    if (numeric_ids <= 0).any() or (numeric_ids % 1 != 0).any():
        raise ValueError("Route ID must contain positive integers")
    routes = X.drop(columns="Service Level").groupby(ids, observed=True)
    if (routes.nunique() > 1).any().any():
        raise ValueError(
            "Each Route ID must describe a single route, mode and distance"
        )
    pairs = [
        tuple(sorted((origin.casefold(), destination.casefold())))
        for origin, destination in zip(X["Origin"], X["Destination"])
    ]
    groups, labels = pd.factorize(pd.Series(pairs), sort=True)
    if len(labels) < 3:
        raise ValueError(
            "Need at least 3 distinct endpoint pairs for grouped validation"
        )
    return groups


class AdvancedCostPredictor:
    """Compare models using grouped validation, then report unseen-pair errors."""

    def __init__(self, model_dir: str | Path = "models/ml/"):
        self.model_dir = Path(model_dir)
        self.models = {}
        self.metrics = {}
        self.best_model = None
        self.split_summary = {}
        self._supported = {}

    @staticmethod
    def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
        """Validate and select only fields that will also be available at inference."""
        if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
            raise ValueError("Expected a non-empty DataFrame with unique column names")
        missing = set(FEATURES).difference(df.columns)
        if missing:
            raise ValueError(f"Missing input columns: {sorted(missing)}")
        X = df[list(FEATURES)].copy()
        for column in CATEGORIES:
            if not all(isinstance(value, str) and value.strip() for value in X[column]):
                raise ValueError(f"{column} must contain non-blank text")
            X[column] = X[column].str.strip()
        if X["Origin"].str.casefold().eq(X["Destination"].str.casefold()).any():
            raise ValueError("Origin and Destination must differ")
        X["Distance btw"] = _numeric(X["Distance btw"])
        if (X["Distance btw"] <= 0).any():
            raise ValueError("Distance btw must be positive")
        return X

    def train_models(self, df: pd.DataFrame, target_col: str = "Total_Cost") -> dict:
        """Select by grouped CV MAE on training data, retaining the evaluated fits."""
        X = self.prepare_features(df)
        if "Route ID" not in df or target_col not in df:
            raise ValueError(f"Training requires Route ID and {target_col}")
        if target_col in FEATURES or target_col == "Route ID":
            raise ValueError("The target must be separate from the input fields")
        y = _numeric(df[target_col])
        if (y < 0).any():
            raise ValueError(f"{target_col} must be non-negative")

        ids = df["Route ID"]
        groups = _route_groups(X, ids)
        split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train, test = next(split.split(X, groups=groups))
        train_groups = groups[train]
        X_train, y_train = X.iloc[train], y.iloc[train]
        supported = {
            key: set(X_train[key])
            for key in ("Service Level", "Mode of Transportation")
        }
        for field, values in supported.items():
            if not X.iloc[test][field].isin(values).all():
                raise ValueError(f"Held-out {field} values are missing from training")

        n_groups = len(np.unique(train_groups))
        folds = GroupKFold(n_splits=min(4, n_groups))
        models = _candidates()
        cv_mae = {}
        for name, model in models.items():
            scores = cross_val_score(
                model,
                X_train,
                y_train,
                groups=train_groups,
                cv=folds,
                scoring="neg_mean_absolute_error",
                error_score="raise",
            )
            cv_mae[name] = float(-scores.mean())
        best_model = min(cv_mae, key=cv_mae.get)

        X_test, y_test = X.iloc[test], y.iloc[test]
        metrics = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            mse = float(mean_squared_error(y_test, predictions))
            metrics[name] = {
                "cv_mae": cv_mae[name],
                "mae": float(mean_absolute_error(y_test, predictions)),
                "mse": mse,
                "rmse": mse**0.5,
                "r2": float(r2_score(y_test, predictions))
                if y_test.nunique() > 1
                else None,
            }

        self.models = models
        self.best_model = best_model
        self.metrics = metrics
        self._supported = supported
        self.split_summary = {
            "train_rows": len(train),
            "test_rows": len(test),
            "train_groups": n_groups,
            "test_groups": len(np.unique(groups[test])),
            "train_route_ids": ids.iloc[train].unique().tolist(),
            "test_route_ids": ids.iloc[test].unique().tolist(),
        }
        return metrics

    def predict_cost(self, features: dict, model_name: str = "best") -> dict:
        """Estimate a price for a known service and mode, allowing new locations."""
        if not self.models:
            raise RuntimeError("Train or load models before prediction")
        if model_name == "best":
            model_name = self.best_model
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        if not isinstance(features, dict) or set(features) != set(FEATURES):
            raise ValueError(f"Prediction requires exactly these fields: {FEATURES}")
        X = self.prepare_features(pd.DataFrame([features]))
        for column, supported in self._supported.items():
            if X.at[0, column] not in supported:
                raise ValueError(f"Unknown {column}. Choose from {sorted(supported)}")
        prediction = float(self.models[model_name].predict(X)[0])
        if not np.isfinite(prediction) or prediction < 0:
            raise ValueError("Model returned an invalid price")
        return {
            "predicted_cost": prediction,
            "model_used": model_name,
            "features_used": len(FEATURES),
        }

    def optimize_route(
        self,
        origin: str,
        destination: str,
        available_modes: list[str],
        available_services: list[str],
        distance_km: float,
    ) -> dict:
        """Compare estimates at one supplied distance. Savings are a modeled spread."""
        if not available_modes or not available_services:
            raise ValueError("Provide at least one mode and service")
        options = []
        for mode, service in product(available_modes, available_services):
            fields = {
                "Origin": origin,
                "Destination": destination,
                "Mode of Transportation": mode,
                "Service Level": service,
                "Distance btw": distance_km,
            }
            options.append({**fields, **self.predict_cost(fields)})
        options.sort(key=lambda option: option["predicted_cost"])
        return {
            "best_option": options[0],
            "all_options": options,
            "cost_savings": options[-1]["predicted_cost"]
            - options[0]["predicted_cost"],
            "recommendations": options[:3],
        }

    def get_feature_importance(self, model_name: str = "random_forest") -> dict:
        if model_name != "random_forest" or model_name not in self.models:
            return {}
        forest = self.models[model_name]
        names = forest["encode"].get_feature_names_out()
        weights = zip(names, forest["model"].feature_importances_)
        return dict(sorted(weights, key=lambda pair: pair[1], reverse=True))

    def get_model_performance(self) -> dict:
        """Return held-out R² by model. Constant test targets have no defined R²."""
        return {name: scores["r2"] for name, scores in self.metrics.items()}

    def save_models(self) -> Path:
        """Persist fitted estimators and selection together, only on explicit request."""
        if not self.models:
            raise RuntimeError("Train models before saving")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_dir / "predictor.joblib"
        joblib.dump(
            {
                "features": FEATURES,
                "models": self.models,
                "metrics": self.metrics,
                "best_model": self.best_model,
                "split_summary": self.split_summary,
                "supported": self._supported,
            },
            path,
        )
        return path

    def load_trained_models(self) -> None:
        """Load only your own trusted local files. Joblib can execute arbitrary code."""
        bundle = joblib.load(self.model_dir / "predictor.joblib")
        mappings = ("models", "metrics", "split_summary", "supported")
        if (
            not isinstance(bundle, dict)
            or bundle.get("features") != FEATURES
            or not all(isinstance(bundle.get(key), dict) for key in mappings)
            or bundle.get("best_model") not in bundle["models"]
            or bundle["metrics"].keys() != bundle["models"].keys()
            or set(bundle["supported"]) != {"Service Level", "Mode of Transportation"}
        ):
            raise ValueError("Incompatible cost prediction model")
        self.models = bundle["models"]
        self.metrics = bundle["metrics"]
        self.best_model = bundle["best_model"]
        self.split_summary = bundle["split_summary"]
        self._supported = bundle["supported"]
