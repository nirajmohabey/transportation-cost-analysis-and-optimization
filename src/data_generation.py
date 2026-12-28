"""Generate a reproducible synthetic catalog without replacing the bundled CSVs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

COUNTRIES = ("United States", "China", "India", "Brazil", "Russia")
RATES = {"First_Class": 0.15, "Business Class": 0.10, "Economy Class": 0.05}
CARRIERS = range(1, 11)


def generate_routes_data(rng):
    rows = []
    for mode in ("Sea", "Air"):
        for origin, destination in combinations(COUNTRIES, 2):
            distance = int(rng.integers(500, 5000))
            rows.extend(
                [
                    (origin, destination, mode, distance),
                    (destination, origin, mode, distance),
                ]
            )
    routes = pd.DataFrame(
        rows, columns=["Origin", "Destination", "Mode of Transportation", "Distance btw"]
    )
    routes["Route ID"] = np.arange(1, len(routes) + 1)
    return routes


def generate_services_data(routes):
    return pd.DataFrame(
        [
            (rid, f"com{cid}", cid, level, rate)
            for rid in routes["Route ID"]
            for cid in CARRIERS
            for level, rate in RATES.items()
        ],
        columns=["Route ID", "Company Name", "Company ID", "Service Level", "Cost per km ($)"],
    )


def generate_trips_data(routes, rng):
    n = len(routes)
    departures = pd.Timestamp("2024-02-01 08:00") + pd.to_timedelta(
        rng.integers(0, 480, n), unit="min"
    )
    estimates = rng.integers(120, 301, n)
    delays = rng.integers(-60, 61, n)
    return pd.DataFrame(
        {
            "Route ID": routes["Route ID"],
            "Company ID": rng.choice(CARRIERS, size=n),
            "Depart DateTime": departures,
            "Reach DateTime": departures + pd.to_timedelta(estimates + delays, unit="min"),
            "Estimated Time": estimates,
            "Delays": delays,
        }
    )


def main(output_dir="output/sample_data", seed=42):
    output = Path(output_dir)
    if output.resolve() == Path(__file__).resolve().parents[1] / "data":
        raise ValueError("Choose a separate output directory to preserve the source data")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    routes = generate_routes_data(rng)
    services = generate_services_data(routes)
    trips = generate_trips_data(routes, rng)
    for name, frame in (("routes", routes), ("services", services), ("trips", trips)):
        frame.to_csv(output / f"{name}.csv", index=False)
        print(f"Wrote {len(frame)} rows to {output / (name + '.csv')}")
    return routes, services, trips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output/sample_data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.output_dir, args.seed)
