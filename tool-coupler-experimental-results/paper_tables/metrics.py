"""Combine scored cases, matched Qwen usage and campaign-wide Jev accounting."""

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd


def workflow_metrics(results: Path, order: list[str]) -> pd.DataFrame:
    """Build one summary row per workflow without dropping unmeasured failures.

    :param results: Directory containing the published analysis ledgers.
    :param order: Manuscript workflow order including native A.
    :return: Full scores, matched performance and known costs by workflow.
    """
    cases = pd.read_csv(
        results / "cases.csv.gz", usecols=["workflow", "case_id", "passed"]
    )
    duplicates = cases.duplicated(["workflow", "case_id"])
    if duplicates.any() or not cases.passed.isin([0, 1]).all():
        raise ValueError("Expected one binary score per workflow and case")
    scores = cases.groupby("workflow").passed.agg(correct="sum", scored="size")
    scores["accuracy_pct"] = [
        (Decimal(100 * correct) / scored).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        for correct, scored in scores.itertuples(index=False, name=None)
    ]

    usage = pd.read_csv(results / "usage.csv")
    usage = usage.set_index(["scope", "workflow"], verify_integrity=True)
    common = usage.loc["common"].loc[order]
    if not common.scored.equals(scores.scored.reindex(common.index)):
        raise ValueError("Scored case counts disagree with usage ledger")
    if common.measured.nunique() != 1 or not common.measured.gt(0).all():
        raise ValueError("Inconsistent matched case counts")
    matched = common.loc[:, "measured":"execution_output_tokens"].add_prefix("matched_")
    observed = usage.loc["observed"].loc[order]
    scores["observed_cases"] = observed.measured
    scores["observed_qwen_tokens"] = observed.tokens

    costs = pd.read_csv(results / "costs.csv")
    costs = costs.set_index("workflow", verify_integrity=True)
    if set(costs.index) != set(order) - {"A"}:
        raise ValueError("Expected cost records for every retrieval workflow")
    costs.loc["A"] = 0
    for scope in ("live", "experimental"):
        costs[f"{scope}_tokens"] = (
            costs[f"{scope}_input_tokens"] + costs[f"{scope}_output_tokens"]
        )
    summary = scores.join(matched).join(costs.add_prefix("jev_"))
    return summary.loc[order]


def rank_workflows(results: Path, metrics: pd.DataFrame) -> pd.DataFrame:
    """Rank multi-turn workflows and estimate base inference plus full Jev fees.

    :param results: Directory containing observed usage and category scores.
    :param metrics: Workflow summary with campaign-wide Jev totals.
    :return: Leaderboard sorted by unrounded mean category accuracy.
    """
    cases = pd.read_csv(
        results / "cases.csv.gz", usecols=["workflow", "category", "passed"]
    )
    categories = cases.groupby(["workflow", "category"]).passed.mean().unstack()
    if categories.shape[1] != 4 or categories.isna().any().any():
        raise ValueError("Expected four multi-turn scores per workflow")
    # Remove floating-point noise when equal scores have different category splits.
    accuracy = categories.mean(axis=1).round(12)
    board = metrics[["correct", "scored", "observed_cases"]].copy()
    board["rank"] = accuracy.rank(method="min", ascending=False).astype(int)
    board["model"] = "Qwen3-4B-Instruct-2507 (FC)"
    board["multi_turn_pct"] = [
        (Decimal(str(accuracy.loc[name])) * 100).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        for name in board.index
    ]

    usage = pd.read_csv(results / "usage.csv")
    observed = usage[usage.scope == "observed"].set_index(
        "workflow", verify_integrity=True
    )
    # Summing requests and dividing by cases gives equal weight to each case.
    # The matched request mean includes both planning and execution.
    board["latency_cases"] = metrics.matched_measured
    board["mean_inference_s_per_case"] = (
        metrics.matched_request_n * metrics.matched_request_mean_s
        / board.latency_cases
    )
    board["observed_inference_s_per_case"] = (
        observed.request_n * observed.request_mean_s / observed.measured
    )
    # BFCL records execution latencies in the result. Planning is timed separately.
    board["execution_mean_s"] = observed.execution_mean_s
    board["execution_p95_s"] = observed.execution_p95_s
    board["execution_count"] = observed.execution_n
    board["request_mean_s"] = observed.request_mean_s
    board["request_p95_s"] = observed.request_p95_s
    board["request_count"] = observed.request_n
    board["request_seconds"] = observed.request_n * observed.request_mean_s
    # Pin the BFCL local model estimate from bfcl_eval/constants/eval_config.py.
    # This is a benchmark convention, not the actual H200 allocation price.
    hourly_price_usd = 23.92
    concurrent_requests = 100
    board["base_usd"] = (
        board.request_seconds / 3600 * hourly_price_usd / concurrent_requests
    )
    board["jev_live_usd"] = metrics.jev_recorded_usd
    board["jev_reused_usd"] = metrics.jev_avoided_usd
    board["jev_full_usd"] = metrics.jev_experimental_known_usd
    board["estimated_total_usd"] = (
        board.base_usd + board.jev_full_usd
    )
    board["unknown_jev_fees"] = metrics.jev_unknown_fees
    board["qwen_tokens"] = metrics.observed_qwen_tokens.astype(int)
    board["jev_live_tokens"] = metrics.jev_live_tokens
    board["jev_full_tokens"] = metrics.jev_experimental_tokens
    board["total_tokens"] = board.qwen_tokens + board.jev_full_tokens
    return board.sort_values("rank", kind="stable")
