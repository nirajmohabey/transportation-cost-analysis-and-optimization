"""Compare transportation quotes and summarize actual trips independently."""

import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ROUTE = ["Route ID", "Origin", "Destination", "Mode of Transportation"]
PAIR = ["Route ID", "Company ID"]
PRICE = "Cost per km ($)"


def _read_csv(path, columns, numeric):
    # Check the original fields before pandas can rename duplicate headers
    # or treat an extra leading field as a row index. "NA" can be a place.
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True, skipinitialspace=True)
        header = [name.strip() for name in next(reader, [])]
        if "" in header or len(set(header)) != len(header):
            raise ValueError(f"{path.name} has blank or duplicate column names")
        missing = set(columns) - set(header)
        if missing:
            raise ValueError(f"{path.name} is missing {', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path.name} line {reader.line_num} must have {len(header)} fields")
            rows.append(row)
    frame = pd.DataFrame(rows, columns=header, dtype=str)[columns].copy()
    for col in columns:
        frame[col] = frame[col].str.strip()
        if frame[col].eq("").any():
            raise ValueError(f"{path.name} has a blank {col}")
        if col not in numeric:
            continue
        if col in PAIR:
            if not frame[col].str.fullmatch(r"[0-9]+").all():
                raise ValueError(f"{path.name} requires integer {col} values")
            ids = [int(value) for value in frame[col]]
            if any(not 0 < value < 2**63 for value in ids):
                raise ValueError(f"{path.name} requires positive 64-bit {col} values")
            frame[col] = pd.Series(ids, dtype="int64")
            continue

        value = pd.to_numeric(frame[col], errors="coerce")
        if not np.isfinite(value).all() or (col != "Delays" and value.le(0).any()):
            raise ValueError(f"{path.name} has an invalid {col}")
        # Preserve the original decimal strings until the quote is rounded.
        if col not in (PRICE, "Distance btw"):
            frame[col] = value.astype("float64")
    return frame


def _quote(distance, rate):
    try:
        amount = (Decimal(distance) * Decimal(rate)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise ValueError("services.csv contains a quote outside the supported cost range") from exc
    if amount <= 0:
        raise ValueError("services.csv contains a quote that rounds to zero cents")
    return float(amount)


class TransportationCostOptimizer:
    """Keep each service offer and each observed trip at its original grain."""

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
        self.error = None
        self.routes_df = self.service_df = self.analysis_df = self.trip_df = None

    def load_data(self) -> bool:
        """Reject invalid or ambiguous inputs without retaining a prior result."""
        try:
            routes = _read_csv(
                self.data_dir / "routes.csv", ROUTE + ["Distance btw"], ["Route ID", "Distance btw"]
            )
            services = _read_csv(
                self.data_dir / "services.csv", PAIR + ["Company Name", "Service Level", PRICE],
                PAIR + [PRICE],
            )
            trips = _read_csv(
                self.data_dir / "trips.csv",
                PAIR + ["Depart DateTime", "Reach DateTime", "Estimated Time", "Delays"],
                PAIR + ["Estimated Time", "Delays"],
            )
            if routes.empty or services.empty:
                raise ValueError("routes.csv and services.csv must contain data")
            if routes["Route ID"].duplicated().any():
                raise ValueError("routes.csv has duplicate Route ID values")
            if routes["Origin"].str.casefold().eq(routes["Destination"].str.casefold()).any():
                raise ValueError("routes.csv Origin and Destination must differ")
            if services.duplicated(PAIR + ["Service Level"]).any():
                raise ValueError("services.csv has duplicate route, company and service level quotes")
            if services.groupby("Company ID")["Company Name"].nunique().gt(1).any():
                raise ValueError("services.csv has conflicting names for a Company ID")

            offers = services.merge(routes, on="Route ID", how="left", validate="many_to_one")
            if offers["Distance btw"].isna().any():
                raise ValueError("services.csv references an unknown Route ID")
            offers["Total_Cost"] = [_quote(d, r) for d, r in zip(offers["Distance btw"], offers[PRICE])]
            routes["Distance btw"] = routes["Distance btw"].astype(float)
            services[PRICE] = services[PRICE].astype(float)
            offers = offers.astype({"Distance btw": float, PRICE: float})

            # A trip identifies a carrier and route, but records no service level.
            carriers = offers[ROUTE + ["Distance btw", "Company ID", "Company Name"]].drop_duplicates()
            trips = trips.merge(carriers, on=PAIR, how="left", validate="many_to_one")
            if trips["Company Name"].isna().any():
                raise ValueError("trips.csv references an unknown route and company combination")
            fmt = "%Y-%m-%d %H:%M:%S"
            depart = pd.to_datetime(trips["Depart DateTime"], format=fmt, errors="coerce")
            reach = pd.to_datetime(trips["Reach DateTime"], format=fmt, errors="coerce")
            elapsed = (reach - depart).dt.total_seconds() / 60
            trips["Actual_Duration"] = trips["Estimated Time"] + trips["Delays"]
            if elapsed.le(0).any() or not np.allclose(elapsed, trips["Actual_Duration"], rtol=0):
                raise ValueError("trips.csv timestamps must agree with Estimated Time plus Delays")
        except (OSError, ValueError, OverflowError, csv.Error) as exc:
            self.routes_df = self.service_df = self.analysis_df = self.trip_df = None
            self.error = str(exc)
            return False

        self.error = None
        self.routes_df, self.service_df = routes, services
        self.analysis_df, self.trip_df = offers, trips
        return True

    def _offers(self, offers):
        if self.analysis_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        return self.analysis_df if offers is None else offers

    def get_cost_analysis_by_service_level(self, offers=None) -> pd.DataFrame:
        return self._offers(offers).groupby("Service Level")["Total_Cost"].agg(
            ["count", "mean", "min", "max", "std"]
        ).round(2)

    def get_route_optimization_recommendations(self, offers=None) -> dict:
        """Compare carriers on the same route and service level, retaining ties."""
        offers = self._offers(offers)
        costs = offers.groupby(ROUTE + ["Service Level"])["Total_Cost"]
        ranges = costs.agg(Min_Cost="min", Max_Cost="max").reset_index()
        gaps = ranges[ranges["Max_Cost"] > ranges["Min_Cost"]].copy()
        gaps["Potential_Savings"] = (gaps["Max_Cost"] - gaps["Min_Cost"]).round(2)
        gaps["Savings_Percentage"] = (100 * gaps["Potential_Savings"] / gaps["Max_Cost"]).round(2)
        return {
            "cheapest_options": offers[offers["Total_Cost"] == costs.transform("min")],
            "expensive_options": offers[offers["Total_Cost"] == costs.transform("max")],
            "savings_opportunities": gaps.sort_values("Potential_Savings", ascending=False),
        }

    def get_company_performance_analysis(self, offers=None, trips=None) -> pd.DataFrame:
        """Aggregate before joining so service filters and repeat trips cannot change each other's means."""
        offers = self._offers(offers)
        trips = self.trip_df if trips is None else trips
        quotes = offers.groupby("Company ID").agg(
            Offer_Count=("Total_Cost", "size"), Avg_Cost=("Total_Cost", "mean"),
            Cost_Std=("Total_Cost", "std"),
        )
        history = trips.groupby("Company ID").agg(
            Trip_Count=("Delays", "size"), Avg_Delay=("Delays", "mean"),
            Min_Delay=("Delays", "min"), Max_Delay=("Delays", "max"),
            Delay_Std=("Delays", "std"), Avg_Duration=("Actual_Duration", "mean"),
        )
        performance = quotes.join(history, how="outer").round(2)
        for col in ("Offer_Count", "Trip_Count"):
            performance[col] = performance[col].fillna(0).astype("int64")
        names = self.service_df.groupby("Company ID")["Company Name"].first()
        performance.insert(0, "Company Name", names.reindex(performance.index))
        return performance

    def generate_optimization_report(self, offers=None, trips=None) -> str:
        """Use the same filtered quote and trip populations as the dashboard."""
        offers = self._offers(offers)
        trips = self.trip_df if trips is None else trips
        delay = f"{trips['Delays'].mean():.2f} min" if len(trips) else "N/A"
        costs = self.get_cost_analysis_by_service_level(offers)
        gaps = self.get_route_optimization_recommendations(offers)["savings_opportunities"]
        performance = self.get_company_performance_analysis(offers, trips)
        report = [
            "TRANSPORTATION COST OPTIMIZATION REPORT",
            f"Distinct quoted routes: {offers['Route ID'].nunique()}",
            f"Service offers: {len(offers)}",
            f"Distinct traveled routes: {trips['Route ID'].nunique()}",
            f"Recorded trips: {len(trips)}",
            f"Average delay: {delay}",
            "Service-level filters apply only to quotes. Negative delays indicate early arrivals.",
            "",
            "QUOTED COST BY SERVICE LEVEL (USD)",
            costs.to_string(na_rep="N/A") if len(costs) else "No offers selected.",
            "",
            "QUOTE COMPARISONS WITHIN EACH ROUTE AND SERVICE LEVEL",
            "Differences compare the highest and lowest quotes. Actual spending is unknown.",
        ]
        if gaps.empty:
            report.append("No positive quote differences in this selection.")
        else:
            for _, row in gaps.iterrows():
                report.append(
                    f"Route {row['Route ID']} ({row['Origin']} -> {row['Destination']}, "
                    f"{row['Mode of Transportation']}), {row['Service Level']}: "
                    f"${row['Min_Cost']:.2f} to ${row['Max_Cost']:.2f}, "
                    f"difference ${row['Potential_Savings']:.2f} ({row['Savings_Percentage']:.1f}%)"
                )
        report.extend([
            "",
            "COMPANY QUOTES (USD) AND OBSERVED TRIPS (MINUTES)",
            performance.to_string(na_rep="N/A") if len(performance) else "No companies selected.",
        ])
        return "\n".join(report)


def main():
    optimizer = TransportationCostOptimizer()
    if not optimizer.load_data():
        raise SystemExit(optimizer.error)
    report = optimizer.generate_optimization_report()
    print(report)
    path = ROOT / "output" / "reports" / "analysis_report.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    main()
