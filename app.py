"""Interactive Management Decision-Support Web Application (Streamlit)."""

from __future__ import annotations

import hashlib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    compute_daily_trend,
    compute_financial_summary,
    compute_segment_breakdown,
    generate_management_insights,
)
from data_loader import DataQualityReport, DataValidationError, load_and_clean_csv
from scenario_engine import ScenarioParams, simulate_scenario, solve_goal_seek

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clear_upload_state() -> None:
    """Remove session-specific uploaded dataset and derived state."""
    for key in ("df_clean", "quality_report", "upload_signature"):
        st.session_state.pop(key, None)


def _fmt_inr(value: float) -> str:
    """Format INR currency compactly and readably."""
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:,.2f} Cr"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:,.2f} L"
    return f"₹{value:,.0f}"


def _render_upload_section() -> None:
    """Render sidebar file uploader with privacy notice and session-state isolation."""
    st.sidebar.header("1. Data Upload")
    st.sidebar.info(
        "**Classroom Notice:** Do not upload confidential, proprietary, or personal customer data "
        "to this public application. Uploaded files are processed in memory for your session only."
    )

    uploaded_file = st.sidebar.file_uploader(
        "Upload orders CSV",
        type=["csv"],
        help="Upload any compatible e-commerce orders CSV regardless of filename.",
    )

    if uploaded_file is None:
        if "df_clean" in st.session_state:
            _clear_upload_state()
        return

    file_bytes = uploaded_file.getvalue()
    sig = (uploaded_file.name, len(file_bytes), hashlib.sha256(file_bytes).hexdigest())

    if st.session_state.get("upload_signature") != sig:
        _clear_upload_state()
        try:
            df_clean, report = load_and_clean_csv(file_bytes)
            st.session_state["df_clean"] = df_clean
            st.session_state["quality_report"] = report
            st.session_state["upload_signature"] = sig
        except DataValidationError as exc:
            st.sidebar.error(f"Invalid dataset: {exc}")
            st.error(f"**Dataset Validation Error:** {exc}")
            return
        except Exception as exc:
            st.sidebar.error(f"Unexpected error reading file: {exc}")
            st.error(f"**Could not process uploaded file:** {exc}")
            return


def _render_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar segment filters and return the filtered DataFrame."""
    st.sidebar.header("2. Segment Filters")

    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()
    date_range = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    categories = sorted(df["Category"].unique().tolist())
    campaigns = sorted(df["Campaign"].unique().tolist())
    channels = sorted(df["Sales_Channel"].unique().tolist())
    cities = sorted(df["City"].unique().tolist())

    sel_cats = st.sidebar.multiselect("Category", categories, default=categories)
    sel_camps = st.sidebar.multiselect("Campaign", campaigns, default=campaigns)
    sel_chans = st.sidebar.multiselect("Sales Channel", channels, default=channels)
    sel_cities = st.sidebar.multiselect("City", cities, default=cities)
    ret_filter = st.sidebar.radio(
        "Return Status",
        options=["All", "Not Returned Only", "Returned Only"],
        index=0,
    )

    mask = (
        (df["Order_Date"].dt.date >= start_d)
        & (df["Order_Date"].dt.date <= end_d)
        & (df["Category"].isin(sel_cats))
        & (df["Campaign"].isin(sel_camps))
        & (df["Sales_Channel"].isin(sel_chans))
        & (df["City"].isin(sel_cities))
    )
    if ret_filter == "Not Returned Only":
        mask = mask & (~df["Is_Returned"])
    elif ret_filter == "Returned Only":
        mask = mask & df["Is_Returned"]

    return df.loc[mask].copy()


def _render_overview_tab(df: pd.DataFrame, report: DataQualityReport) -> None:
    """Render Executive Overview, KPI cards, Financial Waterfall, and Data Quality summary."""
    summary = compute_financial_summary(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ordered Net Sales", _fmt_inr(summary.ordered_net_sales), f"{summary.orders:,} orders")
    c2.metric("Realized Revenue", _fmt_inr(summary.realized_revenue), f"-{_fmt_inr(summary.refunded_sales)} returned")
    c3.metric(
        "Contribution Profit",
        _fmt_inr(summary.contribution_profit),
        f"{summary.profit_margin_realized_pct:.1f}% margin (realized)",
    )
    c4.metric(
        "Return & Late Rates",
        f"{summary.return_rate_pct:.1f}% returns",
        f"{summary.late_delivery_rate_pct:.1f}% late deliveries",
    )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Gross Sales (List)", _fmt_inr(summary.gross_sales))
    c6.metric("Discounts Given", _fmt_inr(summary.discounts), f"{summary.avg_discount_pct:.1f}% avg discount")
    c7.metric("Avg Order Value (Realized)", f"₹{summary.avg_order_value_realized:,.0f}")
    rating_str = f"{summary.avg_rating:.2f} / 5.0" if summary.avg_rating is not None else "N/A"
    c8.metric("Avg Customer Rating", rating_str)

    st.markdown("### Financial Reconciliation Waterfall (Historical Actuals)")
    st.caption(
        "**Formula:** `Realized Revenue = Ordered Net Sales − Refunded Returns` | "
        "`Contribution Profit = Realized Revenue − COGS − Delivery Cost − Return Handling Cost` | "
        "**Primary Margin Denominator:** `Realized Revenue` (also reported on Ordered Net Sales: "
        f"{summary.profit_margin_net_pct:.1f}%). Reconciliation gap: `₹{summary.reconciliation_gap:,.4f}`."
    )

    waterfall_fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=[
                "absolute",
                "relative",
                "total",
                "relative",
                "total",
                "relative",
                "relative",
                "relative",
                "total",
            ],
            x=[
                "Gross Sales",
                "Discounts",
                "Ordered Net Sales",
                "Refunded Returns",
                "Realized Revenue",
                "Product Cost (COGS)",
                "Delivery Cost",
                "Return Handling",
                "Contribution Profit",
            ],
            y=[
                summary.gross_sales,
                -summary.discounts,
                0,
                -summary.refunded_sales,
                0,
                -summary.cogs,
                -summary.delivery_cost,
                -summary.return_handling_cost,
                0,
            ],
            connector={"line": {"color": "#888"}},
            decreasing={"marker": {"color": "#d62728"}},
            increasing={"marker": {"color": "#2ca02c"}},
            totals={"marker": {"color": "#1f77b4"}},
        )
    )
    waterfall_fig.update_layout(height=420, margin=dict(t=20, b=20, l=20, r=20), yaxis_title="INR (₹)")
    st.plotly_chart(waterfall_fig, use_container_width=True)

    daily = compute_daily_trend(df)
    if not daily.empty:
        st.markdown("### Daily Realized Revenue vs. Contribution Profit")
        trend_fig = go.Figure()
        trend_fig.add_trace(
            go.Scatter(
                x=daily["Date"],
                y=daily["Realized_Revenue_INR"],
                name="Realized Revenue (₹)",
                mode="lines+markers",
            )
        )
        trend_fig.add_trace(
            go.Scatter(
                x=daily["Date"],
                y=daily["Contribution_Profit_INR"],
                name="Contribution Profit (₹)",
                mode="lines+markers",
            )
        )
        trend_fig.update_layout(height=340, margin=dict(t=20, b=20, l=20, r=20), yaxis_title="INR (₹)")
        st.plotly_chart(trend_fig, use_container_width=True)

    with st.expander("Data Quality & Cleaning Summary"):
        st.write(
            f"- **Rows loaded:** {report.raw_rows:,} | **Clean rows:** {report.clean_rows:,} | "
            f"**Date range:** {report.date_min} to {report.date_max}"
        )
        st.write(
            f"- **City aliases standardized:** {report.city_standardized_count:,} | "
            f"**Duplicate Order IDs removed:** {report.duplicate_order_ids:,} | "
            f"**Max row-level profit reconciliation diff:** ₹{report.max_profit_reconciliation_diff:.2e}"
        )
        for note in report.notes:
            st.write(f"- {note}")


def _render_drivers_tab(df: pd.DataFrame) -> None:
    """Render Segment Breakdowns, Return/Delivery Diagnostics, and Management Insights."""
    st.markdown("## Management Insights")
    for item in generate_management_insights(df):
        if item["severity"] == "critical":
            st.error(f"**{item['title']}:** {item['detail']}")
        elif item["severity"] == "warning":
            st.warning(f"**{item['title']}:** {item['detail']}")
        else:
            st.info(f"**{item['title']}:** {item['detail']}")

    st.markdown("### Profitability by Business Segment")
    dim = st.selectbox(
        "Inspect Dimension",
        options=["Campaign", "Category", "Sales_Channel", "City", "Product"],
        index=0,
    )
    seg_df = compute_segment_breakdown(df, dim)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_profit = px.bar(
            seg_df,
            x="Contribution_Profit_INR",
            y=dim,
            orientation="h",
            color="Profit_Margin_Pct",
            color_continuous_scale="RdYlGn",
            title=f"Contribution Profit & Margin (%) by {dim}",
            labels={"Contribution_Profit_INR": "Contribution Profit (₹)", "Profit_Margin_Pct": "Margin (%)"},
        )
        fig_profit.update_layout(height=380, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_profit, use_container_width=True)

    with col_b:
        fig_ret = px.bar(
            seg_df.sort_values("Return_Rate_Pct", ascending=True),
            x="Return_Rate_Pct",
            y=dim,
            orientation="h",
            color="Avg_Discount_Pct",
            color_continuous_scale="OrRd",
            title=f"Return Rate (%) & Avg Discount (%) by {dim}",
            labels={"Return_Rate_Pct": "Return Rate (%)", "Avg_Discount_Pct": "Avg Discount (%)"},
        )
        fig_ret.update_layout(height=380, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_ret, use_container_width=True)

    display_cols = [
        dim,
        "Orders",
        "Realized_Revenue_INR",
        "Contribution_Profit_INR",
        "Profit_Margin_Pct",
        "Avg_Discount_Pct",
        "Return_Rate_Pct",
        "Late_Delivery_Rate_Pct",
        "Avg_Rating",
    ]
    st.dataframe(
        seg_df[display_cols].style.format(
            {
                "Orders": "{:,}",
                "Realized_Revenue_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Profit_Margin_Pct": "{:.1f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Return_Rate_Pct": "{:.1f}%",
                "Late_Delivery_Rate_Pct": "{:.1f}%",
                "Avg_Rating": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

    col_c, col_d = st.columns(2)
    with col_c:
        ret_only = df[df["Is_Returned"]]
        if not ret_only.empty:
            reasons = (
                ret_only.groupby("Return_Reason")
                .agg(Returned_Orders=("Order_ID", "count"), Profit_Loss=("Contribution_Profit_INR", "sum"))
                .reset_index()
                .sort_values("Returned_Orders", ascending=True)
            )
            fig_reasons = px.bar(
                reasons,
                x="Returned_Orders",
                y="Return_Reason",
                orientation="h",
                title="Returned Orders by Return Reason",
                labels={"Returned_Orders": "Returned Orders", "Return_Reason": "Reason"},
            )
            fig_reasons.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_reasons, use_container_width=True)

    with col_d:
        delivery_perf = (
            df.assign(Delivery_Status=df["Is_Late"].map({True: "Late Delivery", False: "On-Time Delivery"}))
            .groupby("Delivery_Status")
            .agg(
                Orders=("Order_ID", "count"),
                Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
                Avg_Rating=("Customer_Rating", "mean"),
            )
            .reset_index()
        )
        fig_deliv = px.bar(
            delivery_perf,
            x="Delivery_Status",
            y="Return_Rate_Pct",
            color="Avg_Rating",
            text_auto=".1f",
            title="On-Time vs. Late Delivery: Return Rate (%) & Avg Rating",
            labels={"Return_Rate_Pct": "Return Rate (%)", "Delivery_Status": ""},
        )
        fig_deliv.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_deliv, use_container_width=True)


def _render_scenario_tab(df: pd.DataFrame) -> None:
    """Render What-If Scenario Simulator and Goal-Seeking Tool."""
    st.warning(
        "**Scenario Assumptions & Interpretation:** Results below compare **Actual Historical Baseline** "
        "against **Hypothetical Scenario Estimates**. Historical associations (e.g., between discounts, "
        "delivery speed, and returns) are not proven causal relationships, and simulated gains are not "
        "guaranteed outcomes. Interactions (such as lower returns reducing both lost revenue and return "
        "handling costs) are modeled without double-counting."
    )

    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.markdown("### Scenario Levers")
        scope_col = st.selectbox(
            "Target Scope",
            options=["All Orders", "Campaign", "Category", "Sales_Channel", "City"],
            index=0,
        )
        scope_val = "All"
        if scope_col != "All Orders":
            options = sorted(df[scope_col].unique().tolist())
            scope_val = st.selectbox(f"Select {scope_col}", options=options)

        disc_delta = st.slider("Discount Change (percentage points)", -15.0, 10.0, 0.0, 0.5)
        ret_cut = st.slider("Return Rate Reduction (%)", 0.0, 60.0, 0.0, 2.5)
        deliv_chg = st.slider("Delivery Cost Change (%)", -30.0, 20.0, 0.0, 1.0)
        cogs_chg = st.slider("Unit Cost / COGS Change (%)", -20.0, 20.0, 0.0, 1.0)
        rh_chg = st.slider("Per-Return Handling Cost Change (%)", -40.0, 20.0, 0.0, 2.0)
        elasticity = st.slider(
            "Volume Elasticity to Discount Change",
            -1.0,
            0.0,
            0.0,
            0.05,
            help="0.0 = pure unit-economics impact (constant order volume). Negative values model lower order volume when discounts are cut.",
        )

    params = ScenarioParams(
        discount_delta_pp=disc_delta,
        return_reduction_pct=ret_cut,
        delivery_cost_change_pct=deliv_chg,
        cogs_change_pct=cogs_chg,
        return_handling_change_pct=rh_chg,
        volume_elasticity_to_discount=elasticity,
        scope_column=scope_col,
        scope_value=scope_val,
    )
    res = simulate_scenario(df, params)

    with col_right:
        st.markdown("### Baseline vs. Hypothetical Scenario")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Simulated Profit",
            _fmt_inr(res.simulated.contribution_profit),
            f"{res.profit_delta:+,.0f} ₹",
        )
        m2.metric(
            "Simulated Margin (Realized)",
            f"{res.simulated.profit_margin_realized_pct:.2f}%",
            f"{res.margin_realized_delta_pp:+.2f} pp",
        )
        m3.metric(
            "Simulated Realized Revenue",
            _fmt_inr(res.simulated.realized_revenue),
            f"{res.realized_revenue_delta:+,.0f} ₹",
        )
        m4.metric(
            "Simulated Return Rate",
            f"{res.simulated.return_rate_pct:.2f}%",
            f"{res.return_rate_delta_pp:+.2f} pp",
            delta_color="inverse",
        )

        comp_df = pd.DataFrame(
            {
                "Metric": ["Realized Revenue", "COGS", "Delivery + Return Handling", "Contribution Profit"],
                "Actual Baseline": [
                    res.baseline.realized_revenue,
                    res.baseline.cogs,
                    res.baseline.delivery_cost + res.baseline.return_handling_cost,
                    res.baseline.contribution_profit,
                ],
                "Hypothetical Scenario": [
                    res.simulated.realized_revenue,
                    res.simulated.cogs,
                    res.simulated.delivery_cost + res.simulated.return_handling_cost,
                    res.simulated.contribution_profit,
                ],
            }
        )
        comp_melted = comp_df.melt(id_vars="Metric", var_name="Case", value_name="INR")
        fig_comp = px.bar(
            comp_melted,
            x="Metric",
            y="INR",
            color="Case",
            barmode="group",
            title="Baseline vs. Hypothetical Scenario Financial Comparison",
        )
        fig_comp.update_layout(height=360, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_comp, use_container_width=True)

    st.divider()
    st.markdown("### Goal-Seeking Assistant")
    st.caption(
        "Specify a profitability target and realistic upper bounds for operational levers. "
        "The solver searches for a balanced intervention mix and distinguishes targets that are "
        "proven unattainable within bounds from cases where heuristic search did not find a solution."
    )

    g1, g2, g3 = st.columns(3)
    with g1:
        target_type_label = st.radio(
            "Target Metric",
            options=["Target Profit Margin (% of Realized Revenue)", "Target Contribution Profit (INR)"],
        )
        is_margin_target = "Margin" in target_type_label
        default_target = (
            round(res.baseline.profit_margin_realized_pct + 5.0, 1)
            if is_margin_target
            else round(res.baseline.contribution_profit * 1.25, -3)
        )
        target_val = st.number_input("Target Value", value=float(default_target))

    with g2:
        max_disc = st.number_input("Max Discount Cut (pp)", min_value=0.0, max_value=30.0, value=8.0, step=1.0)
        max_ret = st.number_input("Max Return Reduction (%)", min_value=0.0, max_value=80.0, value=35.0, step=5.0)

    with g3:
        max_deliv = st.number_input("Max Delivery Cost Reduction (%)", min_value=0.0, max_value=50.0, value=15.0, step=5.0)
        max_cogs = st.number_input("Max COGS Reduction (%)", min_value=0.0, max_value=30.0, value=5.0, step=1.0)

    if st.button("Find Feasible Intervention Mix", type="primary"):
        gs = solve_goal_seek(
            df=df,
            target_metric="margin_realized_pct" if is_margin_target else "profit",
            target_value=target_val,
            max_discount_cut_pp=max_disc,
            max_return_reduction_pct=max_ret,
            max_delivery_reduction_pct=max_deliv,
            max_cogs_reduction_pct=max_cogs,
            volume_elasticity_to_discount=elasticity,
            scope_column=scope_col,
            scope_value=scope_val,
        )
        if gs.status in ("achieved", "already_met"):
            st.success(gs.message)
        elif gs.status == "proven_unattainable":
            st.error(gs.message)
        else:
            st.warning(gs.message)

        p = gs.params
        st.write(
            f"**Recommended Balanced Levers ({scope_col}: {scope_val}):** "
            f"Discount `{p.discount_delta_pp:+.2f} pp` | "
            f"Return Reduction `{p.return_reduction_pct:.1f}%` | "
            f"Delivery Cost `{p.delivery_cost_change_pct:+.1f}%` | "
            f"COGS `{p.cogs_change_pct:+.1f}%` -> "
            f"Projected Profit `{_fmt_inr(gs.scenario_result.simulated.contribution_profit)}` "
            f"({gs.scenario_result.simulated.profit_margin_realized_pct:.2f}% margin)."
        )


def _render_decision_support_tab(df: pd.DataFrame) -> None:
    """Render non-technical Managerial Action Prioritizer."""
    st.markdown("### Prioritized Intervention Opportunities")
    st.caption(
        "Segments are ranked dynamically from the uploaded dataset by profit leakage "
        "(combining low/negative margins, high discounts, and return losses) to help management prioritize."
    )

    dim = st.selectbox(
        "Prioritize by",
        options=["Campaign", "Category", "Product", "Sales_Channel", "City"],
        index=0,
        key="prio_dim",
    )
    seg = compute_segment_breakdown(df, dim)
    if seg.empty:
        return

    overall_margin = compute_financial_summary(df).profit_margin_realized_pct
    seg["Margin_Gap_pp"] = overall_margin - seg["Profit_Margin_Pct"]
    seg["Estimated_Return_Loss_INR"] = (
        df[df["Is_Returned"]].groupby(dim)["Contribution_Profit_INR"].sum().reindex(seg[dim]).fillna(0.0).to_numpy()
    )

    def _recommend_action(row: pd.Series) -> str:
        actions: list[str] = []
        if row["Avg_Discount_Pct"] > df["Discount_Pct"].mean() + 3:
            actions.append("Tighten discount caps")
        if row["Return_Rate_Pct"] > df["Is_Returned"].mean() * 100 + 3:
            actions.append("Address return drivers (sizing/QA)")
        if row["Late_Delivery_Rate_Pct"] > df["Is_Late"].mean() * 100 + 5:
            actions.append("Improve delivery SLA")
        if not actions:
            actions.append("Monitor & protect margin")
        return "; ".join(actions)

    seg["Suggested_Focus"] = seg.apply(_recommend_action, axis=1)
    prio_cols = [
        dim,
        "Orders",
        "Contribution_Profit_INR",
        "Profit_Margin_Pct",
        "Avg_Discount_Pct",
        "Return_Rate_Pct",
        "Late_Delivery_Rate_Pct",
        "Estimated_Return_Loss_INR",
        "Suggested_Focus",
    ]
    st.dataframe(
        seg[prio_cols].style.format(
            {
                "Orders": "{:,}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Profit_Margin_Pct": "{:.1f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Return_Rate_Pct": "{:.1f}%",
                "Late_Delivery_Rate_Pct": "{:.1f}%",
                "Estimated_Return_Loss_INR": "₹{:,.0f}",
            }
        ),
        use_container_width=True,
    )


def main() -> None:
    st.title("E-Commerce Profitability & Decision-Support Dashboard")
    _render_upload_section()

    if "df_clean" not in st.session_state:
        st.info(
            "### Upload an E-Commerce Orders CSV to Begin\n"
            "Use the **Data Upload** panel in the left sidebar to upload a compatible CSV dataset "
            "(for example, `orders.csv` or any identically structured CSV file).\n\n"
            "Uploaded data is processed strictly in memory for your active session and is never saved to disk or shared."
        )
        return

    df_clean: pd.DataFrame = st.session_state["df_clean"]
    report: DataQualityReport = st.session_state["quality_report"]

    filtered_df = _render_filters(df_clean)
    if filtered_df.empty:
        st.warning("No orders match the current filter selection. Please broaden your sidebar filters.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Overview & Reconciliation",
            "Profitability Drivers & Insights",
            "What-If & Goal-Seek Lab",
            "Action Prioritizer",
        ]
    )
    with tab1:
        _render_overview_tab(filtered_df, report)
    with tab2:
        _render_drivers_tab(filtered_df)
    with tab3:
        _render_scenario_tab(filtered_df)
    with tab4:
        _render_decision_support_tab(filtered_df)


if __name__ == "__main__":
    main()
