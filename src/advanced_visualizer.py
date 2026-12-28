"""Optional interactive maps, trip flows and network views for transportation data."""

from collections import defaultdict
from html import escape
from pathlib import Path

import folium
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from folium.plugins import HeatMap
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from src.analyzer import PRICE, ROUTE


def _route_quotes(offers: pd.DataFrame) -> pd.DataFrame:
    return offers.groupby(ROUTE, as_index=False, observed=True)["Total_Cost"].mean()


class AdvancedVisualizer:
    """Build interactive charts from separate service quotes and actual trips."""

    def __init__(self, output_dir="output/advanced_visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.geo_coordinates = {
            "United States": (39.8283, -98.5795),
            "China": (35.8617, 104.1954),
            "India": (20.5937, 78.9629),
            "Brazil": (-14.2350, -51.9253),
            "Russia": (61.5240, 105.3188),
            "Germany": (51.1657, 10.4515),
            "Japan": (36.2048, 138.2529),
            "United Kingdom": (55.3781, -3.4360),
            "France": (46.2276, 2.2137),
            "Canada": (56.1304, -106.3468),
        }

    def _coordinates(self, country: str) -> tuple[float, float]:
        if country not in self.geo_coordinates:
            raise ValueError(f"Missing map coordinates for {country}")
        return self.geo_coordinates[country]

    def _html(self, fig: go.Figure, name: str) -> str:
        path = self.output_dir / name
        fig.write_html(path)
        return str(path)

    def create_3d_cost_heatmap(self, analysis_df: pd.DataFrame) -> str:
        routes = _route_quotes(analysis_df)
        fig = go.Figure()
        for role in ("Origin", "Destination"):
            points = [self._coordinates(country) for country in routes[role]]
            fig.add_trace(
                go.Scatter3d(
                    x=[lon for _, lon in points],
                    y=[lat for lat, _ in points],
                    z=routes["Total_Cost"]
                    if role == "Destination"
                    else np.zeros(len(routes)),
                    text=routes[role].tolist(),
                    customdata=routes[
                        ["Route ID", "Mode of Transportation", "Total_Cost"]
                    ].to_numpy(),
                    mode="markers",
                    name=f"{role}s",
                    marker={"size": 5},
                    hovertemplate=(
                        f"{role} %{{text}}<br>Route %{{customdata[0]}} · %{{customdata[1]}}"
                        "<br>Mean quote $%{customdata[2]:,.2f}<extra></extra>"
                    ),
                )
            )
        for _, origin, destination, _, cost in routes.itertuples(
            index=False, name=None
        ):
            start, end = self._coordinates(origin), self._coordinates(destination)
            fig.add_trace(
                go.Scatter3d(
                    x=[start[1], end[1]],
                    y=[start[0], end[0]],
                    z=[0, cost],
                    mode="lines",
                    line={"color": "gray", "width": 2},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig.update_layout(
            title="Mean quote by route · height at destination",
            scene={
                "xaxis_title": "Longitude",
                "yaxis_title": "Latitude",
                "zaxis_title": "Mean quoted cost ($)",
            },
            height=750,
        )
        return self._html(fig, "3d_cost_heatmap.html")

    def create_geographic_cost_map(self, analysis_df: pd.DataFrame) -> str:
        countries = sorted(set(analysis_df["Origin"]) | set(analysis_df["Destination"]))
        m = folium.Map(tiles="OpenStreetMap")
        heat = []
        for country in countries:
            location = self._coordinates(country)
            offers = analysis_df[
                (analysis_df["Origin"] == country)
                | (analysis_df["Destination"] == country)
            ]
            mean = offers["Total_Cost"].mean()
            heat.append([*location, mean])
            folium.CircleMarker(
                location,
                radius=8,
                color="#254c71",
                fill=True,
                fill_opacity=0.85,
                popup=(
                    f"<b>{escape(country)}</b><br>Mean quote ${mean:,.2f}"
                    f"<br>{offers['Route ID'].nunique()} routes · {len(offers)} offers"
                ),
            ).add_to(m)
        peak = max(row[2] for row in heat)
        if peak > 0:
            HeatMap(
                [[lat, lon, value / peak] for lat, lon, value in heat],
                name="Relative mean quote",
                radius=45,
            ).add_to(m)
        m.fit_bounds([self._coordinates(country) for country in countries])

        # Directions and transport modes share the same geometry. List them in one popup.
        connections = defaultdict(list)
        for route_id, origin, destination, mode, cost in _route_quotes(
            analysis_df
        ).itertuples(index=False, name=None):
            pair = tuple(sorted((origin, destination)))
            mode = escape(mode).replace("$", "&#36;")
            connections[pair].append(
                f"Route {route_id} · {escape(origin)} → {escape(destination)} "
                f"({mode}) · mean quote ${cost:,.2f}"
            )
        for pair, labels in connections.items():
            folium.PolyLine(
                [self._coordinates(country) for country in pair],
                weight=2,
                color="#254c71",
                popup=folium.Popup("<br>".join(labels), max_width=450),
            ).add_to(m)
        folium.LayerControl().add_to(m)
        path = self.output_dir / "geographic_cost_map.html"
        m.save(str(path))
        return str(path)

    def create_network_analysis(self, analysis_df: pd.DataFrame) -> str:
        """Preserve direction while combining parallel routes into one weighted arc."""
        edges = analysis_df.groupby(["Origin", "Destination"], observed=True).agg(
            routes=("Route ID", "nunique"), quote=("Total_Cost", "mean")
        )
        graph = nx.DiGraph()
        for (origin, destination), row in edges.iterrows():
            graph.add_edge(
                origin, destination, routes=int(row["routes"]), quote=row["quote"]
            )

        fig = Figure(figsize=(11, 8), layout="constrained")
        ax = fig.subplots()
        pos = nx.circular_layout(graph)
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=2500, node_color="#d9ecf7")
        nx.draw_networkx_labels(
            graph,
            pos,
            ax=ax,
            font_size=10,
            font_weight="bold",
            labels={country: country.replace(" ", "\n") for country in graph},
        )
        scale = ScalarMappable(
            norm=Normalize(edges["quote"].min(), edges["quote"].max()), cmap="viridis"
        )
        nx.draw_networkx_edges(
            graph,
            pos,
            ax=ax,
            node_size=2500,
            arrows=True,
            arrowsize=18,
            connectionstyle="arc3,rad=0.13",
            width=[edge["routes"] for _, _, edge in graph.edges(data=True)],
            edge_color=[
                scale.to_rgba(edge["quote"]) for _, _, edge in graph.edges(data=True)
            ],
        )
        fig.colorbar(scale, ax=ax, label="Mean quote per offer ($)", shrink=0.8)
        ax.set_title(
            "Quoted connections · arrow width shows distinct routes", weight="bold"
        )
        ax.axis("off")
        ax.margins(0.18)
        path = self.output_dir / "network_analysis.png"
        fig.savefig(path, backend="agg", dpi=150)
        metrics = pd.DataFrame(
            {
                "Outbound_Routes": dict(graph.out_degree(weight="routes")),
                "Inbound_Routes": dict(graph.in_degree(weight="routes")),
                "Degree_Centrality": nx.degree_centrality(graph.to_undirected()),
                "Betweenness_Centrality": nx.betweenness_centrality(graph),
                "Closeness_Centrality": nx.closeness_centrality(graph),
            }
        ).sort_index()
        metrics.to_csv(self.output_dir / "network_metrics.csv", index_label="Country")
        return str(path)

    def create_cost_surface_plot(self, analysis_df: pd.DataFrame) -> str:
        # Plotly z rows are the y axis. Missing pairs must remain gaps, including the diagonal.
        countries = sorted(set(analysis_df["Origin"]) | set(analysis_df["Destination"]))
        costs = analysis_df.pivot_table(
            index="Destination", columns="Origin", values="Total_Cost", aggfunc="mean"
        ).reindex(index=countries, columns=countries)
        positions = list(range(len(countries)))
        ticks = {"tickvals": positions, "ticktext": countries}
        fig = go.Figure(
            go.Surface(
                x=positions,
                y=positions,
                z=costs.to_numpy(),
                connectgaps=False,
                colorscale="Viridis",
                colorbar={"title": "Mean quote ($)"},
                hoverinfo="skip",
            )
        )
        # A sparse pair may have no adjacent quotes to form a surface.
        y, x = np.where(costs.notna())
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=costs.to_numpy()[y, x],
                text=[f"{countries[i]} → {countries[j]}" for i, j in zip(x, y)],
                mode="markers",
                marker={"size": 4, "color": "#173854"},
                hovertemplate="%{text}<br>$%{z:,.2f}<extra></extra>",
                showlegend=False,
            )
        )
        fig.update_layout(
            title="Mean quote per offer across modes and service levels",
            scene={
                "xaxis": {"title": "Origin", **ticks},
                "yaxis": {"title": "Destination", **ticks},
                "zaxis_title": "Mean quote ($)",
            },
            height=750,
        )
        return self._html(fig, "cost_surface_plot.html")

    def create_route_flow_diagram(self, trips: pd.DataFrame) -> str:
        fig = go.Figure()
        if trips.empty:
            fig.add_annotation(text="No recorded trips", showarrow=False)
        else:
            counts = trips.groupby(["Origin", "Destination"], observed=True).size()
            origins = sorted(trips["Origin"].unique())
            destinations = sorted(trips["Destination"].unique())
            source = {name: i for i, name in enumerate(origins)}
            target = {name: i + len(origins) for i, name in enumerate(destinations)}
            fig.add_trace(
                go.Sankey(
                    node={
                        "label": [f"From {c}" for c in origins]
                        + [f"To {c}" for c in destinations]
                    },
                    link={
                        "source": [source[a] for a, _ in counts.index],
                        "target": [target[b] for _, b in counts.index],
                        "value": counts.to_list(),
                    },
                )
            )
        fig.update_layout(title="Recorded trips by origin and destination")
        return self._html(fig, "route_flow_diagram.html")

    def create_cost_geographic_heatmap(self, analysis_df: pd.DataFrame) -> str:
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Origin", "Destination"),
            specs=[[{"type": "geo"}, {"type": "geo"}]],
        )
        for col, role in enumerate(("Origin", "Destination"), start=1):
            means = analysis_df.groupby(role, observed=True)["Total_Cost"].mean()
            points = [self._coordinates(country) for country in means.index]
            fig.add_trace(
                go.Scattergeo(
                    lat=[lat for lat, _ in points],
                    lon=[lon for _, lon in points],
                    text=means.index.tolist(),
                    mode="markers",
                    name=role,
                    marker={
                        "size": 18,
                        "color": means.to_list(),
                        "coloraxis": "coloraxis",
                    },
                    hovertemplate="%{text}<br>Mean quote $%{marker.color:,.2f}<extra></extra>",
                ),
                row=1,
                col=col,
            )
        fig.update_geos(showland=True, landcolor="#e8edf1")
        fig.update_layout(
            title="Mean quote per offer by country",
            showlegend=False,
            coloraxis={
                "colorscale": "Viridis",
                "colorbar": {"title": "Mean quote ($)"},
            },
        )
        return self._html(fig, "geographic_cost_heatmap.html")

    def create_advanced_correlation_matrix(self, analysis_df: pd.DataFrame) -> str:
        """Exclude identifiers, which are categorical even when represented as integers."""
        matrix = analysis_df[["Distance btw", PRICE, "Total_Cost"]].corr().to_numpy()
        labels = ["Distance (km)", "Rate ($/km)", "Quoted cost ($)"]
        fig = Figure(figsize=(8, 6), layout="constrained")
        ax = fig.subplots()
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        fig.colorbar(image, ax=ax, shrink=0.8)
        ax.set_xticks(range(len(labels)), labels=labels)
        ax.set_yticks(range(len(labels)), labels=labels)
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(
                col,
                row,
                f"{value:.2f}".replace("-0.00", "0.00")
                if np.isfinite(value)
                else "N/A",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.65 else "black",
            )
        ax.set_title(
            "Offer correlations · quoted cost is distance × rate", pad=16, weight="bold"
        )
        path = self.output_dir / "advanced_correlation_matrix.png"
        fig.savefig(path, backend="agg", dpi=150)
        return str(path)

    def create_interactive_dashboard(
        self, analysis_df: pd.DataFrame, trips: pd.DataFrame
    ) -> str:
        fig = make_subplots(
            rows=3,
            cols=2,
            subplot_titles=(
                "Quoted costs by service level",
                "Highest mean quotes by route ID",
                "Offers by service level",
                "Mean signed delay by carrier ID",
                "Distance and quoted cost",
                "Recorded trip delays",
            ),
            specs=[[{}, {}], [{"type": "domain"}, {}], [{}, {}]],
        )
        for level, offers in analysis_df.groupby("Service Level", observed=True):
            fig.add_trace(go.Box(y=offers["Total_Cost"], name=level), row=1, col=1)
        top = _route_quotes(analysis_df).nlargest(10, "Total_Cost", keep="all")
        fig.add_trace(
            go.Bar(
                x=top["Route ID"].astype(str),
                y=top["Total_Cost"],
                text=top["Origin"]
                + " → "
                + top["Destination"]
                + " · "
                + top["Mode of Transportation"],
                textposition="none",
                hovertemplate="Route %{x} · %{text}<br>Mean quote $%{y:,.2f}<extra></extra>",
                name="Mean quoted cost",
            ),
            row=1,
            col=2,
        )
        fig.update_xaxes(type="category", row=1, col=2)
        counts = analysis_df["Service Level"].value_counts()
        fig.add_trace(
            go.Pie(
                labels=counts.index,
                values=counts.values,
                textinfo="label+percent",
                name="Service offers",
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=analysis_df["Distance btw"],
                y=analysis_df["Total_Cost"],
                mode="markers",
                name="Service offers",
            ),
            row=3,
            col=1,
        )
        fig.update_xaxes(title_text="Distance (km)", row=3, col=1)
        for row, col in [(1, 1), (1, 2), (3, 1)]:
            fig.update_yaxes(title_text="Quoted cost ($)", row=row, col=col)

        if trips.empty:
            for row in (2, 3):
                fig.add_annotation(
                    text="No recorded trips", showarrow=False, row=row, col=2
                )
        else:
            delays = trips.groupby("Company ID", observed=True)["Delays"].agg(
                ["mean", "size"]
            )
            fig.add_trace(
                go.Bar(
                    x=delays.index.astype(str),
                    y=delays["mean"],
                    customdata=delays["size"],
                    hovertemplate="Carrier %{x} · %{customdata} trips<br>%{y:.1f} min<extra></extra>",
                    name="Mean delay",
                ),
                row=2,
                col=2,
            )
            fig.update_xaxes(type="category", row=2, col=2)
            fig.update_yaxes(title_text="Minutes (negative means early)", row=2, col=2)
            fig.add_trace(go.Histogram(x=trips["Delays"], name="Trips"), row=3, col=2)
            fig.update_xaxes(title_text="Signed delay (minutes)", row=3, col=2)
            fig.update_yaxes(title_text="Trips", row=3, col=2)
        fig.update_layout(
            title="Transportation quotes and observed trips",
            height=1200,
            showlegend=False,
        )
        return self._html(fig, "interactive_dashboard.html")

    def generate_all_advanced_visualizations(
        self, analysis_df: pd.DataFrame, trips: pd.DataFrame
    ) -> list[str]:
        """Return all eight chart paths and the network table. Let export errors propagate."""
        return [
            self.create_3d_cost_heatmap(analysis_df),
            self.create_geographic_cost_map(analysis_df),
            self.create_network_analysis(analysis_df),
            str(self.output_dir / "network_metrics.csv"),
            self.create_cost_surface_plot(analysis_df),
            self.create_route_flow_diagram(trips),
            self.create_cost_geographic_heatmap(analysis_df),
            self.create_advanced_correlation_matrix(analysis_df),
            self.create_interactive_dashboard(analysis_df, trips),
        ]
