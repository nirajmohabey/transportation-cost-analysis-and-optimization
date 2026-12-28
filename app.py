"""Streamlit explorer for carrier quotes and observed trips."""

import plotly.express as px
import streamlit as st

from src.analyzer import TransportationCostOptimizer


def filter_data(offers, trips, service=None, mode=None, company=None):
    """Only quotes carry a service level. Keep the trip sample independent."""
    for column, value in (("Mode of Transportation", mode), ("Company ID", company)):
        if value is not None:
            offers = offers.loc[offers[column] == value]
            trips = trips.loc[trips[column] == value]
    if service is not None:
        offers = offers.loc[offers["Service Level"] == service]
    return offers, trips


def reset_filters():
    for field in ("service", "mode", "company"):
        st.session_state[field] = None


def chart(fig, height=310):
    fig.update_layout(margin={"l": 0, "r": 0, "t": 15, "b": 0}, height=height, showlegend=False)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def show_costs(offers):
    for col, dimension, title in zip(
        st.columns(2),
        ["Service Level", "Mode of Transportation"],
        ["Mean quote by service", "Mean quote by mode"],
    ):
        with col:
            st.subheader(title)
            means = offers.groupby(dimension, as_index=False)["Total_Cost"].mean()
            fig = px.bar(
                means,
                x=dimension,
                y="Total_Cost",
                text_auto=".2f",
                labels={"Total_Cost": "Mean quote ($)"},
                color_discrete_sequence=["#247989"],
            )
            chart(fig.update_xaxes(title=None).update_yaxes(tickprefix="$"))


def show_routes(offers):
    st.subheader("Highest mean quotes by route")
    st.caption("Top 10 including ties. Each route has a distinct ID, direction and mode.")
    by_route = (
        offers.groupby(
            ["Route ID", "Origin", "Destination", "Mode of Transportation"], as_index=False
        )["Total_Cost"]
        .mean()
        .nlargest(10, "Total_Cost", keep="all")
    )
    by_route["Route"] = (
        "#"
        + by_route["Route ID"].astype(str)
        + "  "
        + by_route["Origin"]
        + " → "
        + by_route["Destination"]
        + " · "
        + by_route["Mode of Transportation"]
    )
    fig = px.bar(
        by_route,
        x="Total_Cost",
        y="Route",
        orientation="h",
        text_auto=".2f",
        labels={"Total_Cost": "Mean quote ($)"},
        color_discrete_sequence=["#247989"],
    )
    chart(
        fig.update_yaxes(autorange="reversed", title=None).update_xaxes(tickprefix="$"),
        height=max(310, 27 * len(by_route) + 60),
    )
    st.subheader("Distance and quoted price")
    fig = px.scatter(
        offers,
        x="Distance btw",
        y="Total_Cost",
        color="Service Level",
        hover_data=["Route ID", "Origin", "Destination", "Mode of Transportation"],
        labels={"Total_Cost": "Quote ($)", "Distance btw": "Distance (km)"},
    )
    fig.update_layout(legend={"orientation": "h", "y": 1.2}, height=350)
    st.plotly_chart(fig, width="stretch")


def show_performance(optimizer, offers, trips):
    st.subheader("Carrier performance")
    st.caption("Negative delays mean early arrivals. A blank delay means no recorded trips.")
    perf = optimizer.get_company_performance_analysis(offers, trips).reset_index()
    observed = perf.loc[perf["Trip_Count"] > 0]
    if observed.empty:
        st.info("No recorded trips match this mode and company.")
    else:
        fig = px.bar(
            observed,
            x=observed["Company ID"].map(lambda i: f"Company {i}"),
            y="Avg_Delay",
            text_auto=".2f",
            hover_data=["Trip_Count", "Company Name"],
            labels={"Avg_Delay": "Mean delay (min)"},
            color_discrete_sequence=["#247989"],
        )
        chart(fig.update_xaxes(title=None).update_yaxes(zeroline=True))
    st.dataframe(
        perf,
        hide_index=True,
        width="stretch",
        column_config={
            "Avg_Cost": st.column_config.NumberColumn("Mean quote", format="$%.2f"),
            "Avg_Delay": st.column_config.NumberColumn("Mean delay (min)", format="%.2f"),
            "Company ID": "Company",
            "Company Name": "Name",
            "Offer_Count": "Quotes",
            "Trip_Count": "Trips",
        },
        column_order=[
            "Company ID",
            "Company Name",
            "Trip_Count",
            "Avg_Delay",
            "Offer_Count",
            "Avg_Cost",
        ],
    )


def show_gaps(optimizer, offers):
    st.subheader("Quote differences")
    st.caption(
        "Compare the highest and lowest quotes for the same route and service level. "
        "A difference is a possible price reduction. Actual spend is unknown."
    )
    gaps = optimizer.get_route_optimization_recommendations(offers)["savings_opportunities"]
    if gaps.empty:
        if offers.duplicated(["Route ID", "Service Level"]).any():
            st.info("All comparable carriers quote the same price.")
        else:
            st.info("No route and service in this selection has quotes from two carriers.")
        return
    st.dataframe(
        gaps.rename(
            columns={
                "Min_Cost": "Low ($)",
                "Max_Cost": "High ($)",
                "Potential_Savings": "Difference ($)",
                "Savings_Percentage": "Difference (%)",
            }
        ),
        hide_index=True,
        width="stretch",
    )


def main(data_dir=None):
    st.set_page_config(page_title="Transportation costs", layout="wide")
    st.title("Transportation costs")
    optimizer = TransportationCostOptimizer(data_dir)
    # Read all three small files together on every rerun, including error recovery.
    if not optimizer.load_data():
        st.error(f"Could not load the transportation data. {optimizer.error}")
        st.button("Reload data")
        return

    quotes = optimizer.analysis_df
    with st.sidebar:
        st.header("Explore")
        view = st.selectbox(
            "Analysis",
            [
                "Cost Analysis",
                "Route Optimization",
                "Company Performance",
                "Savings Opportunities",
            ],
            key="view",
        )
        st.subheader("Filters")
        mode = st.selectbox(
            "Transportation mode",
            sorted(quotes["Mode of Transportation"].unique()),
            index=None,
            key="mode",
            placeholder="All modes",
        )
        company = st.selectbox(
            "Company",
            sorted(quotes["Company ID"].unique().tolist()),
            index=None,
            format_func=lambda x: f"Company {x}",
            key="company",
            placeholder="All companies",
        )
        service = st.selectbox(
            "Service level",
            sorted(quotes["Service Level"].unique()),
            index=None,
            key="service",
            placeholder="All levels",
        )
        st.caption("Service level filters quotes only. Trip records omit service level.")
        st.button("Reset filters", on_click=reset_filters, key="reset", width="stretch")
        st.button("Reload data", width="stretch")

    offers, trips = filter_data(quotes, optimizer.trip_df, service, mode, company)
    st.caption("Prices are carrier quotes in US dollars. Delays come from recorded trips.")
    cols = st.container(horizontal=True, horizontal_alignment="distribute", gap="medium")
    cols.metric("Quoted routes", f"{offers['Route ID'].nunique():,}", width="content")
    cols.metric("Quotes", f"{len(offers):,}", width="content")
    cols.metric(
        "Mean quote",
        "—" if offers.empty else f"${offers['Total_Cost'].mean():,.2f}",
        width="content",
    )
    cols.metric("Trips", f"{len(trips):,}", width="content")
    cols.metric(
        "Mean delay", "—" if trips.empty else f"{trips['Delays'].mean():+.2f} min", width="content"
    )
    if service is not None:
        st.caption("Trip counts and delays cover all service levels.")
    st.divider()

    if offers.empty:
        st.info("No quotes match these filters. Change a filter or reset the selection.")
    if view == "Company Performance":
        show_performance(optimizer, offers, trips)
    elif not offers.empty:
        if view == "Cost Analysis":
            show_costs(offers)
        elif view == "Route Optimization":
            show_routes(offers)
        else:
            show_gaps(optimizer, offers)

    if offers.empty and trips.empty:
        return
    with st.sidebar:
        st.subheader("Downloads")
        scope = (
            f"Mode = {mode or 'All'}\nCompany ID = {company or 'All'}\n"
            f"Service level (quotes only) = {service or 'All'}\n\n"
        )
        st.download_button(
            "Download report",
            scope + optimizer.generate_optimization_report(offers, trips),
            "transportation_report.txt",
            "text/plain",
            type="primary",
            width="stretch",
        )
        for label, data in (("Quotes", offers), ("Trips", trips)):
            if not data.empty:
                st.download_button(
                    f"{label} CSV",
                    data.to_csv(index=False),
                    f"{label.lower()}.csv",
                    "text/csv",
                    width="stretch",
                )
    st.subheader("Filtered records")
    for label, data in (("Quotes", offers), ("Trips", trips)):
        if not data.empty:
            with st.expander(f"{label} ({len(data):,})"):
                st.dataframe(data, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
