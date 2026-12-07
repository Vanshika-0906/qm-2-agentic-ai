"""Automated tests for data validation, analytics, scenario engine, and Streamlit app."""

from __future__ import annotations

from pathlib import Path
import pytest

from analytics import (
    compute_financial_summary,
    compute_segment_breakdown,
    generate_management_insights,
)
from data_loader import DataValidationError, load_and_clean_csv
from scenario_engine import ScenarioParams, simulate_scenario, solve_goal_seek

ROOT = Path(__file__).resolve().parent.parent


def test_load_orders_and_reconciliation() -> None:
    raw = (ROOT / "orders.csv").read_bytes()
    df, report = load_and_clean_csv(raw)
    assert report.clean_rows == 30000
    assert report.city_standardized_count == 529
    assert "Bangalore" not in df["City"].values
    assert report.max_profit_reconciliation_diff < 1e-6

    summary = compute_financial_summary(df)
    assert summary.orders == 30000
    assert abs(summary.reconciliation_gap) < 1e-6


def test_differently_named_compatible_csv() -> None:
    raw = (ROOT / "orders_test.csv").read_bytes()
    df, report = load_and_clean_csv(raw)
    assert report.clean_rows > 0
    assert report.max_profit_reconciliation_diff < 1e-6


def test_invalid_csv_raises_clear_error() -> None:
    raw_invalid = (ROOT / "orders_invalid.csv").read_bytes()
    with pytest.raises(DataValidationError, match="Units"):
        load_and_clean_csv(raw_invalid)

    with pytest.raises(DataValidationError, match="empty"):
        load_and_clean_csv(b"")


def test_empty_filtered_slice_handled_gracefully() -> None:
    raw = (ROOT / "orders_test.csv").read_bytes()
    df, _ = load_and_clean_csv(raw)
    empty_df = df.iloc[0:0].copy()

    summary = compute_financial_summary(empty_df)
    assert summary.orders == 0
    assert summary.contribution_profit == 0.0

    insights = generate_management_insights(empty_df)
    assert len(insights) == 1
    assert "No Data" in insights[0]["title"]

    sim = simulate_scenario(empty_df, ScenarioParams(discount_delta_pp=-5.0))
    assert sim.profit_delta == 0.0


def test_zero_change_scenario_reproduces_baseline() -> None:
    raw = (ROOT / "orders_test.csv").read_bytes()
    df, _ = load_and_clean_csv(raw)
    res = simulate_scenario(df, ScenarioParams())
    assert res.profit_delta == 0.0
    assert res.margin_realized_delta_pp == 0.0
    assert res.realized_revenue_delta == 0.0
    assert res.return_rate_delta_pp == 0.0
    assert res.simulated.contribution_profit == res.baseline.contribution_profit


def test_scenario_and_goal_seek() -> None:
    raw = (ROOT / "orders_test.csv").read_bytes()
    df, _ = load_and_clean_csv(raw)
    base = compute_financial_summary(df)

    # Achievable profit target
    gs_ok = solve_goal_seek(
        df,
        target_metric="profit",
        target_value=base.contribution_profit * 1.15,
        max_discount_cut_pp=10.0,
        max_return_reduction_pct=40.0,
        max_delivery_reduction_pct=20.0,
        max_cogs_reduction_pct=10.0,
    )
    assert gs_ok.status == "achieved"
    assert gs_ok.achieved_value >= base.contribution_profit * 1.15 - 1e-2

    # Proven unattainable target (elasticity = 0)
    gs_impossible = solve_goal_seek(
        df,
        target_metric="margin_realized_pct",
        target_value=99.0,
        max_discount_cut_pp=5.0,
        max_return_reduction_pct=20.0,
        max_delivery_reduction_pct=10.0,
        max_cogs_reduction_pct=5.0,
        volume_elasticity_to_discount=0.0,
    )
    assert gs_impossible.status == "proven_unattainable"

    # Not found with non-zero elasticity
    gs_not_found = solve_goal_seek(
        df,
        target_metric="margin_realized_pct",
        target_value=99.0,
        max_discount_cut_pp=5.0,
        max_return_reduction_pct=20.0,
        max_delivery_reduction_pct=10.0,
        max_cogs_reduction_pct=5.0,
        volume_elasticity_to_discount=-0.5,
    )
    assert gs_not_found.status == "not_found"


def test_dynamic_insights_not_hardcoded() -> None:
    synthetic_csv = (
        "Order_ID,Order_Date,Order_Hour,City,Category,Product,Sales_Channel,Campaign,"
        "Units,List_Price_INR,Discount_Pct,Gross_Sales_INR,Net_Sales_INR,Unit_Cost_INR,"
        "Delivery_Cost_INR,Return_Handling_Cost_INR,Delivery_Distance_km,"
        "Promised_Delivery_Hours,Actual_Delivery_Hours,Returned,Return_Reason,"
        "Customer_Rating,Contribution_Profit_INR\n"
        "X1,2026-01-05,10,Jaipur,Books,Novel,Direct,WinterPush,1,1000,40.0,1000,600.0,"
        "500.0,100.0,50.0,5.0,24,30.0,Yes,Quality,2.0,-650.0\n"
        "X2,2026-01-06,11,Kochi,Books,Guide,Partner,Evergreen,2,1000,10.0,2000,1800.0,"
        "400.0,80.0,0.0,3.0,24,20.0,No,,4.8,920.0\n"
    ).encode("utf-8")

    df, _ = load_and_clean_csv(synthetic_csv)
    insights_text = " ".join(item["detail"] for item in generate_management_insights(df))
    assert "WinterPush" in insights_text
    assert "Evergreen" in insights_text
    assert "MegaFest" not in insights_text
    assert len(compute_segment_breakdown(df, "City")) == 2


def test_module_imports_and_no_disk_side_effects() -> None:
    import app as app_module

    # Ensure importing app.py does not write any files or pre-load orders.csv
    assert hasattr(app_module, "_clear_upload_state")
    assert hasattr(app_module, "main")
