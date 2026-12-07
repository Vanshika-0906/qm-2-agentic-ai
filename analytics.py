"""Descriptive and diagnostic analytics engine (computed dynamically from data)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class FinancialSummary:
    """Reconciled financial and operational KPIs for a dataset slice."""

    orders: int
    units: int
    gross_sales: float
    discounts: float
    ordered_net_sales: float
    refunded_sales: float
    realized_revenue: float
    cogs: float
    delivery_cost: float
    return_handling_cost: float
    contribution_profit: float
    profit_margin_realized_pct: float
    profit_margin_net_pct: float
    avg_discount_pct: float
    return_rate_pct: float
    late_delivery_rate_pct: float
    avg_rating: float | None
    avg_order_value_realized: float
    reconciliation_gap: float


def compute_financial_summary(df: pd.DataFrame) -> FinancialSummary:
    """Compute reconciled financial and operational KPIs for the given DataFrame."""
    if df.empty:
        return FinancialSummary(
            orders=0,
            units=0,
            gross_sales=0.0,
            discounts=0.0,
            ordered_net_sales=0.0,
            refunded_sales=0.0,
            realized_revenue=0.0,
            cogs=0.0,
            delivery_cost=0.0,
            return_handling_cost=0.0,
            contribution_profit=0.0,
            profit_margin_realized_pct=0.0,
            profit_margin_net_pct=0.0,
            avg_discount_pct=0.0,
            return_rate_pct=0.0,
            late_delivery_rate_pct=0.0,
            avg_rating=None,
            avg_order_value_realized=0.0,
            reconciliation_gap=0.0,
        )

    orders = int(len(df))
    units = int(df["Units"].sum())
    gross_sales = float(df["Gross_Sales_INR"].sum())
    ordered_net_sales = float(df["Net_Sales_INR"].sum())
    discounts = float(df["Discount_Amount_INR"].sum())
    refunded_sales = float(df["Refunded_Sales_INR"].sum())
    realized_revenue = float(df["Realized_Revenue_INR"].sum())
    cogs = float(df["COGS_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    contribution_profit = float(df["Contribution_Profit_INR"].sum())
    recomputed = realized_revenue - cogs - delivery_cost - return_handling_cost

    margin_realized = (contribution_profit / realized_revenue * 100.0) if realized_revenue > 0 else 0.0
    margin_net = (contribution_profit / ordered_net_sales * 100.0) if ordered_net_sales > 0 else 0.0
    avg_rating_val = df["Customer_Rating"].mean()
    avg_rating = float(avg_rating_val) if pd.notna(avg_rating_val) else None
    non_returned_orders = int((~df["Is_Returned"]).sum())
    aov_realized = (realized_revenue / non_returned_orders) if non_returned_orders > 0 else 0.0

    return FinancialSummary(
        orders=orders,
        units=units,
        gross_sales=gross_sales,
        discounts=discounts,
        ordered_net_sales=ordered_net_sales,
        refunded_sales=refunded_sales,
        realized_revenue=realized_revenue,
        cogs=cogs,
        delivery_cost=delivery_cost,
        return_handling_cost=return_handling_cost,
        contribution_profit=contribution_profit,
        profit_margin_realized_pct=margin_realized,
        profit_margin_net_pct=margin_net,
        avg_discount_pct=float(df["Discount_Pct"].mean()),
        return_rate_pct=float(df["Is_Returned"].mean() * 100.0),
        late_delivery_rate_pct=float(df["Is_Late"].mean() * 100.0),
        avg_rating=avg_rating,
        avg_order_value_realized=aov_realized,
        reconciliation_gap=contribution_profit - recomputed,
    )


def compute_segment_breakdown(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate orders, revenue, costs, profit, returns, and delivery KPIs by segment."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Ordered_Net_Sales_INR=("Net_Sales_INR", "sum"),
            Refunded_Sales_INR=("Refunded_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
            COGS_INR=("COGS_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Rate_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )

    grouped["Profit_Margin_Pct"] = np.where(
        grouped["Realized_Revenue_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Realized_Revenue_INR"] * 100.0,
        0.0,
    )
    grouped["Profit_Per_Order_INR"] = np.where(
        grouped["Orders"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Orders"],
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True).reset_index(drop=True)


def compute_daily_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily sales, profit, and return rate time series."""
    if df.empty:
        return pd.DataFrame()

    daily = (
        df.groupby(df["Order_Date"].dt.date)
        .agg(
            Orders=("Order_ID", "count"),
            Ordered_Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Rate_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
        )
        .reset_index()
        .rename(columns={"Order_Date": "Date"})
    )
    daily["Profit_Margin_Pct"] = np.where(
        daily["Realized_Revenue_INR"] > 0,
        daily["Contribution_Profit_INR"] / daily["Realized_Revenue_INR"] * 100.0,
        0.0,
    )
    return daily.sort_values("Date").reset_index(drop=True)


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Generate dynamic, data-driven managerial insights from the active dataset.

    Returns a list of dicts with keys: 'title', 'severity', 'detail'.
    """
    if df.empty:
        return [
            {
                "title": "No Data in Current Selection",
                "severity": "info",
                "detail": "Adjust or reset the sidebar filters to inspect profitability drivers.",
            }
        ]

    summary = compute_financial_summary(df)
    insights: list[dict[str, str]] = []

    # 1. Overall profitability & leakage
    discount_pct_of_gross = (
        summary.discounts / summary.gross_sales * 100.0 if summary.gross_sales > 0 else 0.0
    )
    insights.append(
        {
            "title": "Overall Profitability & Revenue Leakage",
            "severity": "warning" if summary.profit_margin_realized_pct < 15.0 else "info",
            "detail": (
                f"Across {summary.orders:,} orders, Gross Sales of ₹{summary.gross_sales:,.0f} "
                f"are reduced by ₹{summary.discounts:,.0f} ({discount_pct_of_gross:.1f}%) in discounts "
                f"and ₹{summary.refunded_sales:,.0f} in refunded returns, leaving ₹{summary.realized_revenue:,.0f} "
                f"in Realized Revenue and ₹{summary.contribution_profit:,.0f} in Contribution Profit "
                f"({summary.profit_margin_realized_pct:.1f}% margin on Realized Revenue)."
            ),
        }
    )

    # 2. Campaign performance
    camp_df = compute_segment_breakdown(df, "Campaign")
    if len(camp_df) >= 2:
        worst_camp = camp_df.iloc[0]
        best_camp = camp_df.iloc[-1]
        insights.append(
            {
                "title": "Campaign Profitability Contrast",
                "severity": "critical" if worst_camp["Contribution_Profit_INR"] < 0 else "warning",
                "detail": (
                    f"'{worst_camp['Campaign']}' is the lowest-profit campaign at "
                    f"₹{worst_camp['Contribution_Profit_INR']:,.0f} ({worst_camp['Profit_Margin_Pct']:.1f}% margin, "
                    f"{worst_camp['Avg_Discount_Pct']:.1f}% avg discount, {worst_camp['Return_Rate_Pct']:.1f}% returns, "
                    f"{worst_camp['Late_Delivery_Rate_Pct']:.1f}% late deliveries). "
                    f"By contrast, '{best_camp['Campaign']}' generated ₹{best_camp['Contribution_Profit_INR']:,.0f} "
                    f"({best_camp['Profit_Margin_Pct']:.1f}% margin)."
                ),
            }
        )

    # 3. Category & product return / margin hotspots
    cat_df = compute_segment_breakdown(df, "Category")
    if not cat_df.empty:
        high_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        low_margin_cat = cat_df.sort_values("Profit_Margin_Pct", ascending=True).iloc[0]
        returned_profit_total = float(df.loc[df["Is_Returned"], "Contribution_Profit_INR"].sum())
        insights.append(
            {
                "title": "Returns & Category Margin Pressure",
                "severity": "warning",
                "detail": (
                    f"Returned orders ({summary.return_rate_pct:.1f}% of orders) generated "
                    f"₹{returned_profit_total:,.0f} in direct contribution losses (lost revenue plus unrecovered COGS, "
                    f"delivery, and return handling). '{high_ret_cat['Category']}' has the highest return rate "
                    f"({high_ret_cat['Return_Rate_Pct']:.1f}%), while '{low_margin_cat['Category']}' has the lowest "
                    f"realized profit margin ({low_margin_cat['Profit_Margin_Pct']:.1f}%)."
                ),
            }
        )

    # 4. Delivery performance & customer rating association
    late_df = df[df["Is_Late"]]
    ontime_df = df[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rat = late_df["Customer_Rating"].mean()
        ontime_rat = ontime_df["Customer_Rating"].mean()
        rating_note = ""
        if pd.notna(late_rat) and pd.notna(ontime_rat):
            rating_note = f" Average rating drops from {ontime_rat:.2f} (on-time) to {late_rat:.2f} (late)."
        insights.append(
            {
                "title": "Delivery SLA & Satisfaction Association",
                "severity": "warning" if summary.late_delivery_rate_pct > 35.0 else "info",
                "detail": (
                    f"{summary.late_delivery_rate_pct:.1f}% of orders arrived after promised delivery hours. "
                    f"Late orders show a {late_ret:.1f}% return rate vs {ontime_ret:.1f}% for on-time orders "
                    f"(observed association, not proven causation).{rating_note}"
                ),
            }
        )

    # 5. Channel & City spread
    chan_df = compute_segment_breakdown(df, "Sales_Channel")
    if len(chan_df) >= 2:
        worst_chan = chan_df.sort_values("Profit_Margin_Pct", ascending=True).iloc[0]
        best_chan = chan_df.sort_values("Profit_Margin_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": "Channel Mix Opportunity",
                "severity": "info",
                "detail": (
                    f"'{worst_chan['Sales_Channel']}' trails at {worst_chan['Profit_Margin_Pct']:.1f}% margin "
                    f"(avg discount {worst_chan['Avg_Discount_Pct']:.1f}%, return rate {worst_chan['Return_Rate_Pct']:.1f}%), "
                    f"compared to '{best_chan['Sales_Channel']}' at {best_chan['Profit_Margin_Pct']:.1f}%."
                ),
            }
        )

    return insights
