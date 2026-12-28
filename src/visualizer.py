"""Headless PNG charts and a text report for service quotes and observed trips."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from src.analyzer import PRICE, ROUTE


def _chart(title: str, *, size=(10, 6)):
    # A standalone figure and the Agg writer need no GUI or global pyplot state.
    fig = Figure(figsize=size, layout="constrained")
    ax = fig.subplots()
    ax.set_title(title, loc="left", fontsize=15, weight="bold", pad=16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    return ax


def _route_labels(rows: pd.DataFrame) -> pd.Series:
    return (
        rows["Route ID"].astype(str)
        + "   "
        + rows["Origin"]
        + " → "
        + rows["Destination"]
        + " · "
        + rows["Mode of Transportation"]
    )


def _summary(offers: pd.DataFrame, trips: pd.DataFrame) -> list[str]:
    lines = [
        (
            f"{len(offers):,} offers across {offers['Route ID'].nunique():,} routes "
            f"from {offers['Company ID'].nunique():,} carriers"
        ),
        f"Mean quoted cost per offer   ${offers['Total_Cost'].mean():,.2f}",
    ]
    if trips.empty:
        lines.append("No observed trips. Delay and arrival metrics are unavailable.")
    else:
        on_time = trips["Delays"].le(0).sum()
        lines.extend(
            [
                (
                    f"{on_time:,} of {len(trips):,} trips arrived on time or early "
                    f"({on_time / len(trips):.1%})"
                ),
                (
                    f"Mean signed delay   {trips['Delays'].mean():+.1f} minutes "
                    "(negative means early)"
                ),
                f"Mean actual duration   {trips['Actual_Duration'].mean():,.1f} minutes",
            ]
        )
    return lines


class TransportationVisualizer:
    """Render offers and trips at their original, separate levels of detail."""

    def __init__(self, output_dir="output/visualizations", report_dir="output/reports"):
        self.output_dir = Path(output_dir)
        self.report_dir = Path(report_dir)

    def _save(self, ax, name: str) -> str:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / name
        ax.figure.savefig(path, backend="agg", dpi=150, facecolor="white")
        return str(path)

    def _mean_quotes(self, offers, group, title, name):
        means = offers.groupby(group, observed=True)["Total_Cost"].mean()
        ax = _chart(title)
        labels = means.index.astype(str)
        bars = ax.bar(labels, means, color="#28749b")
        ax.bar_label(bars, fmt="$%.2f", padding=4)
        ax.set_ylabel("Mean quote per offer ($)")
        ax.margins(y=0.15)
        ax.grid(axis="y", alpha=0.25)
        return self._save(ax, name)

    def create_service_level_costs(self, analysis_df: pd.DataFrame) -> str:
        return self._mean_quotes(
            analysis_df,
            "Service Level",
            "Quoted cost by service level",
            "service_level_costs.png",
        )

    def create_company_costs(self, analysis_df: pd.DataFrame) -> str:
        return self._mean_quotes(
            analysis_df, "Company ID", "Quoted cost by carrier ID", "company_costs.png"
        )

    def create_transportation_mode_costs(self, analysis_df: pd.DataFrame) -> str:
        return self._mean_quotes(
            analysis_df,
            "Mode of Transportation",
            "Quoted cost by transportation mode",
            "transportation_mode_costs.png",
        )

    def create_cost_distribution(self, analysis_df: pd.DataFrame) -> str:
        groups = analysis_df.groupby("Service Level", observed=True)["Total_Cost"]
        ax = _chart("Distribution of quotes by service level")
        ax.hist(
            [values.to_numpy() for _, values in groups],
            label=list(groups.groups),
            bins=16,
            stacked=True,
        )
        ax.set(xlabel="Quoted cost ($)", ylabel="Offers")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        return self._save(ax, "cost_distribution.png")

    def create_cost_statistics(self, analysis_df: pd.DataFrame) -> str:
        stats = analysis_df.groupby("Service Level", observed=True)["Total_Cost"].agg(
            ["min", "mean", "max"]
        )
        ax = _chart("Quote ranges and means by service level")
        levels = stats.index.astype(str)
        ax.hlines(
            levels,
            stats["min"],
            stats["max"],
            color="#28749b",
            linewidth=5,
            label="Minimum to maximum",
        )
        ax.scatter(stats["mean"], levels, s=80, color="#b94713", label="Mean", zorder=3)
        ax.set_xlabel("Quoted cost ($)")
        ax.margins(y=0.35)
        ax.legend(loc="upper left")
        return self._save(ax, "cost_statistics.png")

    def create_expensive_routes(self, analysis_df: pd.DataFrame) -> str:
        means = analysis_df.groupby(ROUTE, observed=True)["Total_Cost"].mean()
        top = means.nlargest(10, keep="all").reset_index()
        ax = _chart("Highest mean quotes by route", size=(12, max(6, 0.4 * len(top))))
        bars = ax.barh(_route_labels(top), top["Total_Cost"], color="#28749b")
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="$%.2f", padding=4)
        ax.margins(x=0.16)
        ax.set_xlabel("Mean quote per offer ($)")
        return self._save(ax, "expensive_routes.png")

    def create_distance_vs_cost(self, analysis_df: pd.DataFrame) -> str:
        ax = _chart("Distance and quoted cost")
        for level, offers in analysis_df.groupby("Service Level", observed=True):
            ax.scatter(
                offers["Distance btw"],
                offers["Total_Cost"],
                alpha=0.7,
                label=level,
            )
        ax.set(xlabel="Route distance (km)", ylabel="Quoted cost ($)")
        ax.legend()
        return self._save(ax, "distance_vs_cost.png")

    def create_service_availability(self, analysis_df: pd.DataFrame) -> str:
        counts = analysis_df.groupby(
            ["Route ID", "Service Level"], observed=True
        ).size()
        by_route = counts.unstack(fill_value=0)
        ax = _chart("Offers available on each route", size=(12, 6))
        bottom = 0
        for level, count in by_route.items():
            ax.bar(
                by_route.index.astype(str),
                count,
                bottom=bottom,
                label=level,
            )
            bottom = bottom + count
        ax.set(xlabel="Route ID", ylabel="Offers")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="upper left", ncols=3)
        ax.margins(y=0.2)
        return self._save(ax, "service_availability.png")

    def create_route_efficiency(self, analysis_df: pd.DataFrame) -> str:
        rates = analysis_df.groupby("Route ID", observed=True)[PRICE].mean()
        ax = _chart("Mean quoted rate on each route", size=(12, 6))
        ax.bar(rates.index.astype(str), rates, color="#28749b")
        ax.set(xlabel="Route ID", ylabel="Mean rate ($/km)")
        return self._save(ax, "route_efficiency.png")

    def create_top_savings_opportunities(self, recommendations: dict) -> str:
        gaps = recommendations["savings_opportunities"].nlargest(
            10, "Potential_Savings", keep="all"
        )
        labels = _route_labels(gaps) + " · " + gaps["Service Level"]
        ax = _chart(
            "Largest quote gaps within the same route and service level",
            size=(13, max(6, 0.4 * len(gaps))),
        )
        bars = ax.barh(labels, gaps["Potential_Savings"], color="#28749b")
        ax.bar_label(bars, fmt="$%.2f", padding=4)
        ax.invert_yaxis()
        ax.margins(x=0.16)
        ax.set_xlabel("Highest quote minus lowest quote ($)")
        return self._save(ax, "top_savings_opportunities.png")

    def create_savings_distribution(self, recommendations: dict) -> str:
        gaps = recommendations["savings_opportunities"]
        ax = _chart("Relative quote gaps within the same route and service level")
        ax.hist(gaps["Savings_Percentage"], color="#28749b", bins=15)
        ax.set(
            xlabel="Gap as a percentage of the highest quote",
            ylabel="Route and service level pairs",
        )
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        return self._save(ax, "savings_distribution.png")

    def create_company_delays(self, trips: pd.DataFrame) -> str:
        means = trips.groupby("Company ID", observed=True)["Delays"].mean()
        ax = _chart("Mean signed delay by carrier")
        bars = ax.bar(means.index.astype(str), means, color="#28749b")
        ax.bar_label(bars, fmt="%+.1f", padding=4)
        ax.axhline(0, color="#45535e", linewidth=1)
        ax.set(xlabel="Carrier ID", ylabel="Minutes (negative means early)")
        ax.margins(y=0.16)
        return self._save(ax, "company_delays.png")

    def create_performance_ranking(self, trips: pd.DataFrame) -> str:
        on_time = (
            trips["Delays"].le(0).groupby(trips["Company ID"]).agg(["mean", "size"])
        )
        on_time = on_time.sort_values("mean", ascending=False)
        labels = [
            f"Carrier {carrier}  (n={count})"
            for carrier, count in on_time["size"].items()
        ]
        ax = _chart("Share of trips arriving on time or early")
        bars = ax.barh(labels, 100 * on_time["mean"], color="#28749b")
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.1f%%", padding=4)
        ax.set(xlabel="Trips at or below the estimated duration (%)", xlim=(0, 112))
        return self._save(ax, "performance_ranking.png")

    def create_cost_vs_delay(self, performance_df: pd.DataFrame) -> str:
        # Only carrier averages are comparable. Trips have no service level or paid cost.
        fig = Figure(figsize=(11, 6), layout="constrained")
        cost, delay = fig.subplots(1, 2, sharey=True)
        carriers = performance_df.index.astype(str)
        cost.barh(carriers, performance_df["Avg_Cost"], color="#28749b")
        delay.barh(carriers, performance_df["Avg_Delay"], color="#b94713")
        cost.set(xlabel="Mean quote per offer ($)", ylabel="Carrier ID")
        delay.set_xlabel("Mean signed delay per trip (minutes)")
        delay.axvline(0, color="#45535e", linewidth=1)
        fig.suptitle(
            "Carrier averages across separate offers and trips",
            weight="bold",
            fontsize=15,
        )
        return self._save(cost, "cost_vs_delay.png")

    def create_summary_dashboard(self, analysis_df, trips) -> str:
        ax = _chart("Transportation summary")
        ax.axis("off")
        ax.text(
            0.02,
            0.9,
            "\n".join(_summary(analysis_df, trips)),
            transform=ax.transAxes,
            va="top",
            fontsize=14,
            linespacing=1.9,
        )
        ax.text(
            0.02,
            0.18,
            "Each quote and trip counts once.\n"
            "Trips record neither a purchased service level nor a paid price.",
            transform=ax.transAxes,
            va="top",
            fontsize=12,
            color="#45535e",
            linespacing=1.5,
        )
        return self._save(ax, "summary_dashboard.png")

    def generate_all_visualizations(
        self,
        analysis_df: pd.DataFrame,
        recommendations: dict,
        performance_df: pd.DataFrame,
        trips: pd.DataFrame,
    ) -> list[str]:
        """Return only charts produced in this run. Propagate any render/write error."""
        files = [
            self.create_service_level_costs(analysis_df),
            self.create_cost_distribution(analysis_df),
            self.create_expensive_routes(analysis_df),
            self.create_cost_statistics(analysis_df),
            self.create_company_costs(analysis_df),
            self.create_transportation_mode_costs(analysis_df),
            self.create_distance_vs_cost(analysis_df),
            self.create_service_availability(analysis_df),
            self.create_route_efficiency(analysis_df),
            self.create_summary_dashboard(analysis_df, trips),
        ]
        if not trips.empty:
            files.append(self.create_company_delays(trips))
            files.append(self.create_performance_ranking(trips))
            paired = performance_df.dropna(subset=["Avg_Cost", "Avg_Delay"])
            if not paired.empty:
                files.append(self.create_cost_vs_delay(paired))
        if not recommendations["savings_opportunities"].empty:
            files.append(self.create_top_savings_opportunities(recommendations))
            files.append(self.create_savings_distribution(recommendations))
        return files

    def generate_insights_report(
        self,
        analysis_df: pd.DataFrame,
        recommendations: dict,
        performance_df: pd.DataFrame,
        trips: pd.DataFrame,
    ) -> str:
        """Write a concise, descriptive report without imputing bookings or spend."""
        lines = [
            "TRANSPORTATION SUMMARY",
            *_summary(analysis_df, trips),
            "",
            "QUOTES BY SERVICE LEVEL",
        ]
        for level, offers in analysis_df.groupby("Service Level", observed=True):
            quotes = offers["Total_Cost"]
            lines.append(
                f"{level}   {len(quotes):,} offers, "
                f"mean ${quotes.mean():,.2f}, range ${quotes.min():,.2f} to ${quotes.max():,.2f}"
            )

        lines.extend(["", "COMPARABLE QUOTES"])
        gaps = recommendations["savings_opportunities"]
        if gaps.empty:
            lines.append(
                "No positive quote gaps within the same route and service level."
            )
        else:
            largest = gaps.nlargest(1, "Potential_Savings").iloc[0]
            lines.extend(
                [
                    f"Route and service level pairs with a price difference   {len(gaps):,}",
                    (
                        f"Largest gap   ${largest['Potential_Savings']:,.2f} "
                        f"({largest['Savings_Percentage']:.1f}% of the highest quote)"
                    ),
                    (
                        f"Example   Route {largest['Route ID']}, {largest['Origin']} to "
                        f"{largest['Destination']} by {largest['Mode of Transportation']}, "
                        f"{largest['Service Level']}. Quotes range from "
                        f"${largest['Min_Cost']:,.2f} to ${largest['Max_Cost']:,.2f}."
                    ),
                ]
            )
        lines.extend(
            [
                "",
                "INTERPRETATION",
                "Trips record neither a purchased service level nor a paid price.",
                "Actual spending and realized savings cannot be inferred from the quotes.",
            ]
        )
        if not trips.empty:
            counts = performance_df.loc[performance_df["Trip_Count"] > 0, "Trip_Count"]
            lines.append(
                f"Carriers with recorded trips   {len(counts):,}. "
                "Check trip counts and route mix before comparing carrier delays."
            )
        self.report_dir.mkdir(parents=True, exist_ok=True)
        path = self.report_dir / "executive_insights_report.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(path)
