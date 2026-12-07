"""What-if scenario simulation, sensitivity analysis, and goal-seeking engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from analytics import FinancialSummary, compute_financial_summary


@dataclass
class ScenarioParams:
    """Decision variables for management what-if simulation."""

    discount_delta_pp: float = 0.0
    return_reduction_pct: float = 0.0
    delivery_cost_change_pct: float = 0.0
    cogs_change_pct: float = 0.0
    return_handling_change_pct: float = 0.0
    volume_elasticity_to_discount: float = 0.0
    scope_column: str = "All Orders"
    scope_value: str = "All"


@dataclass
class ScenarioResult:
    """Comparison between baseline and simulated scenario outcomes."""

    baseline: FinancialSummary
    simulated: FinancialSummary
    profit_delta: float
    margin_realized_delta_pp: float
    realized_revenue_delta: float
    return_rate_delta_pp: float


@dataclass
class GoalSeekResult:
    """Result of goal-seeking optimization within configured intervention bounds."""

    status: Literal["achieved", "proven_unattainable", "not_found", "already_met"]
    message: str
    target_metric: Literal["profit", "margin_realized_pct"]
    target_value: float
    achieved_value: float
    max_achievable_value: float
    params: ScenarioParams
    scenario_result: ScenarioResult


def simulate_scenario(df: pd.DataFrame, params: ScenarioParams) -> ScenarioResult:
    """Simulate financial and operational outcomes under given decision-variable changes.

    When all levers are 0, returns the exact baseline FinancialSummary with zero delta.
    """
    baseline = compute_financial_summary(df)
    if df.empty:
        return ScenarioResult(
            baseline=baseline,
            simulated=baseline,
            profit_delta=0.0,
            margin_realized_delta_pp=0.0,
            realized_revenue_delta=0.0,
            return_rate_delta_pp=0.0,
        )

    if (
        params.discount_delta_pp == 0.0
        and params.return_reduction_pct == 0.0
        and params.delivery_cost_change_pct == 0.0
        and params.cogs_change_pct == 0.0
        and params.return_handling_change_pct == 0.0
    ):
        return ScenarioResult(
            baseline=baseline,
            simulated=baseline,
            profit_delta=0.0,
            margin_realized_delta_pp=0.0,
            realized_revenue_delta=0.0,
            return_rate_delta_pp=0.0,
        )

    if params.scope_column != "All Orders" and params.scope_column in df.columns:
        mask = df[params.scope_column].astype(str) == str(params.scope_value)
    else:
        mask = pd.Series(True, index=df.index)

    # 1. Discount adjustment (preserving exact baseline when delta == 0)
    orig_disc = df["Discount_Pct"].to_numpy(dtype=float)
    new_disc = np.where(
        mask.to_numpy(),
        np.clip(orig_disc + params.discount_delta_pp, 0.0, 90.0),
        orig_disc,
    )
    gross = df["Gross_Sales_INR"].to_numpy(dtype=float)
    net_orig = df["Net_Sales_INR"].to_numpy(dtype=float)
    net_sim = np.where(
        new_disc == orig_disc,
        net_orig,
        net_orig + gross * ((orig_disc - new_disc) / 100.0),
    )

    # 2. Optional demand elasticity to discount change
    actual_disc_delta = new_disc - orig_disc
    vol_mult = np.where(
        mask.to_numpy() & (params.volume_elasticity_to_discount != 0.0),
        np.maximum(0.1, 1.0 + params.volume_elasticity_to_discount * (actual_disc_delta / 100.0)),
        1.0,
    )

    gross_sim = gross * vol_mult
    net_sim = net_sim * vol_mult
    units_sim = df["Units"].to_numpy(dtype=float) * vol_mult
    discounts_sim = gross_sim - net_sim

    # 3. Return rate reduction (expected-value retention of returned orders, avoiding double-counting)
    is_ret = df["Is_Returned"].to_numpy(dtype=float)
    ret_cut = np.where(mask.to_numpy(), np.clip(params.return_reduction_pct / 100.0, 0.0, 1.0), 0.0)
    eff_ret_prob = is_ret * (1.0 - ret_cut)

    refunded_sim = net_sim * eff_ret_prob
    realized_rev_sim = net_sim * (1.0 - eff_ret_prob)

    # 4. Costs (with interaction between return reduction and return handling cost)
    cogs_mult = np.where(mask.to_numpy(), 1.0 + params.cogs_change_pct / 100.0, 1.0)
    deliv_mult = np.where(mask.to_numpy(), 1.0 + params.delivery_cost_change_pct / 100.0, 1.0)
    rh_mult = np.where(mask.to_numpy(), 1.0 + params.return_handling_change_pct / 100.0, 1.0)

    cogs_sim = df["COGS_INR"].to_numpy(dtype=float) * vol_mult * cogs_mult
    deliv_sim = df["Delivery_Cost_INR"].to_numpy(dtype=float) * vol_mult * deliv_mult
    rh_sim = (
        df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
        * vol_mult
        * (1.0 - ret_cut)
        * rh_mult
    )

    profit_sim = realized_rev_sim - cogs_sim - deliv_sim - rh_sim

    tot_realized = float(realized_rev_sim.sum())
    tot_net = float(net_sim.sum())
    tot_profit = float(profit_sim.sum())
    tot_orders_sim = float(vol_mult.sum())
    ret_rate_sim = float((eff_ret_prob * vol_mult).sum() / tot_orders_sim * 100.0) if tot_orders_sim > 0 else 0.0

    margin_realized = (tot_profit / tot_realized * 100.0) if tot_realized > 0 else 0.0
    margin_net = (tot_profit / tot_net * 100.0) if tot_net > 0 else 0.0
    non_ret_orders = float(((1.0 - eff_ret_prob) * vol_mult).sum())
    aov_realized = (tot_realized / non_ret_orders) if non_ret_orders > 0 else 0.0

    simulated = FinancialSummary(
        orders=int(round(tot_orders_sim)),
        units=int(round(units_sim.sum())),
        gross_sales=float(gross_sim.sum()),
        discounts=float(discounts_sim.sum()),
        ordered_net_sales=tot_net,
        refunded_sales=float(refunded_sim.sum()),
        realized_revenue=tot_realized,
        cogs=float(cogs_sim.sum()),
        delivery_cost=float(deliv_sim.sum()),
        return_handling_cost=float(rh_sim.sum()),
        contribution_profit=tot_profit,
        profit_margin_realized_pct=margin_realized,
        profit_margin_net_pct=margin_net,
        avg_discount_pct=float((new_disc * vol_mult).sum() / tot_orders_sim) if tot_orders_sim > 0 else 0.0,
        return_rate_pct=ret_rate_sim,
        late_delivery_rate_pct=baseline.late_delivery_rate_pct,
        avg_rating=baseline.avg_rating,
        avg_order_value_realized=aov_realized,
        reconciliation_gap=0.0,
    )

    return ScenarioResult(
        baseline=baseline,
        simulated=simulated,
        profit_delta=simulated.contribution_profit - baseline.contribution_profit,
        margin_realized_delta_pp=simulated.profit_margin_realized_pct - baseline.profit_margin_realized_pct,
        realized_revenue_delta=simulated.realized_revenue - baseline.realized_revenue,
        return_rate_delta_pp=simulated.return_rate_pct - baseline.return_rate_pct,
    )


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: Literal["profit", "margin_realized_pct"],
    target_value: float,
    max_discount_cut_pp: float = 10.0,
    max_return_reduction_pct: float = 40.0,
    max_delivery_reduction_pct: float = 20.0,
    max_cogs_reduction_pct: float = 10.0,
    volume_elasticity_to_discount: float = 0.0,
    scope_column: str = "All Orders",
    scope_value: str = "All",
) -> GoalSeekResult:
    """Find a balanced intervention mix to reach a target profit or profit margin.

    Distinguishes between:
    - 'already_met': baseline already meets or exceeds target.
    - 'achieved': bisection found a balanced mix within bounds.
    - 'proven_unattainable': when elasticity == 0, profit and margin are monotonically
      increasing in all cost/return/discount-cut levers, so if the upper-bound corner
      cannot reach the target, it is mathematically unattainable within bounds.
    - 'not_found': when elasticity != 0 (non-monotonic), grid + bisection did not
      locate a solution within the search resolution.
    """
    baseline = compute_financial_summary(df)
    current_val = (
        baseline.contribution_profit
        if target_metric == "profit"
        else baseline.profit_margin_realized_pct
    )

    def _params_at(t: float) -> ScenarioParams:
        return ScenarioParams(
            discount_delta_pp=-t * max_discount_cut_pp,
            return_reduction_pct=t * max_return_reduction_pct,
            delivery_cost_change_pct=-t * max_delivery_reduction_pct,
            cogs_change_pct=-t * max_cogs_reduction_pct,
            return_handling_change_pct=0.0,
            volume_elasticity_to_discount=volume_elasticity_to_discount,
            scope_column=scope_column,
            scope_value=scope_value,
        )

    def _eval(t: float) -> tuple[float, ScenarioResult]:
        res = simulate_scenario(df, _params_at(t))
        val = (
            res.simulated.contribution_profit
            if target_metric == "profit"
            else res.simulated.profit_margin_realized_pct
        )
        return val, res

    if current_val >= target_value:
        zero_params = _params_at(0.0)
        zero_res = simulate_scenario(df, zero_params)
        return GoalSeekResult(
            status="already_met",
            message="The current baseline already meets or exceeds the specified target.",
            target_metric=target_metric,
            target_value=target_value,
            achieved_value=current_val,
            max_achievable_value=current_val,
            params=zero_params,
            scenario_result=zero_res,
        )

    max_val, max_res = _eval(1.0)
    if max_val < target_value:
        if volume_elasticity_to_discount == 0.0:
            return GoalSeekResult(
                status="proven_unattainable",
                message=(
                    f"Target is proven unattainable within the configured intervention limits: "
                    f"even at 100% of all selected bounds, maximum achievable is {max_val:,.2f} "
                    f"(below target {target_value:,.2f})."
                ),
                target_metric=target_metric,
                target_value=target_value,
                achieved_value=max_val,
                max_achievable_value=max_val,
                params=_params_at(1.0),
                scenario_result=max_res,
            )
        # With non-zero elasticity, check grid in case intermediate t exceeds t=1.0
        best_t, best_val, best_res = 1.0, max_val, max_res
        for step in range(1, 50):
            t_cand = step / 50.0
            v_cand, r_cand = _eval(t_cand)
            if v_cand > best_val:
                best_t, best_val, best_res = t_cand, v_cand, r_cand
        if best_val < target_value:
            return GoalSeekResult(
                status="not_found",
                message=(
                    f"Search (50-step grid with demand elasticity {volume_elasticity_to_discount:.2f}) "
                    f"did not find a feasible solution reaching {target_value:,.2f}; "
                    f"best found was {best_val:,.2f}."
                ),
                target_metric=target_metric,
                target_value=target_value,
                achieved_value=best_val,
                max_achievable_value=best_val,
                params=_params_at(best_t),
                scenario_result=best_res,
            )
        # Bracket found on grid -> bisect
        lo, hi = 0.0, best_t
    else:
        lo, hi = 0.0, 1.0

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        mid_val, _ = _eval(mid)
        if mid_val >= target_value:
            hi = mid
        else:
            lo = mid

    final_val, final_res = _eval(hi)
    return GoalSeekResult(
        status="achieved",
        message=(
            f"Target reached at {hi * 100:.1f}% of the configured intervention limits."
        ),
        target_metric=target_metric,
        target_value=target_value,
        achieved_value=final_val,
        max_achievable_value=max_val,
        params=_params_at(hi),
        scenario_result=final_res,
    )
