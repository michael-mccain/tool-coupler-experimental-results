"""Aggregate measured work separately from allocated time and historical reuse."""

from decimal import Decimal
from pathlib import Path

import pandas as pd

from nonlp_analysis.execution import save_csv


def account(events: list) -> dict:
    """Count one logical reuse or live attempt per journal event.

    :param events: Verified batch records including failed requests.
    :return: Known fees, coverage and operational and reconstructed usage.
    """
    hits = [e for e in events if e["cache"] == "hit"]
    live = [e for e in events if e["cache"] != "hit"]
    seed = sum(not e["source_workflow"].endswith("-NoNLP") for e in hits)
    paid = sum(
        Decimal(e["consumed_usd"]) for e in live if e["consumed_usd"] is not None
    )
    saved = sum(Decimal(e["consumed_usd"]) for e in hits)
    result = {
        "live_requests": len(live),
        "hits": len(hits),
        "seed_hits": seed,
        "campaign_hits": len(hits) - seed,
        "misses": sum(e["cache"] == "miss" for e in live),
        "hit_pct": 100 * len(hits) / len(events)
        if events and events[0]["cache"]
        else None,
        "retries": sum(e["retry"] > 0 for e in live),
        "unknown_fees": sum(e["consumed_usd"] is None for e in live),
        "recorded_usd": float(paid),
        "avoided_usd": float(saved),
        "experimental_known_usd": float(paid + saved),
        "cache_lookup_s": sum(e.get("lookup_seconds") or 0 for e in events),
        "throttle_s": sum(e.get("throttle_seconds") or 0 for e in events),
    }
    result["successful_misses"] = sum(
        e["cache"] == "miss" and e["status"] == 200 for e in live
    )
    for label, items in (("live", live), ("experimental", events)):
        for field in ("input_tokens", "output_tokens", "seconds"):
            result[label + "_" + field] = sum(
                e[field] for e in items if e[field] is not None
            )
        result[label + "_missing_usage"] = sum(
            e["input_tokens"] is None or e["output_tokens"] is None for e in items
        )
    return result


def latency(values: pd.Series, label: str) -> dict:
    """Summarize only recorded durations.

    :param values: Individual observations in seconds.
    :param label: Measurement unit prefix.
    :return: Sample size and descriptive latency statistics.
    """
    return {
        label + "_n": values.count(),
        label + "_mean_s": values.mean(),
        label + "_median_s": values.median() if values.count() else None,
        label + "_p95_s": values.quantile(0.95),
    }


def usage(
    cases: pd.DataFrame, turns: pd.DataFrame, requests: pd.DataFrame, output: Path
) -> pd.DataFrame:
    """Report efficiency for observed cases and the common trace intersection.

    :param cases: All scored cases, including failures with missing evidence.
    :param turns: Reached turns with graph timings.
    :param requests: Individual planner and execution observations.
    :param output: Case ledger destination.
    :return: Efficiency, request latency and tool coverage by workflow and scope.
    """
    keys = ["workflow", "case_id"]
    ledger = cases.set_index(keys)
    for role in ("planner", "execution"):
        group = requests[requests.role == role].groupby(keys)
        counts = group[["input_tokens", "output_tokens"]].sum()
        counts["requests"] = group.size()
        ledger = ledger.join(counts.add_prefix(role + "_"))
    for col in ledger.columns:
        if col.startswith(("planner_", "execution_")):
            ledger.loc[ledger.measured, col] = ledger.loc[ledger.measured, col].fillna(
                0
            )
    ledger["tokens"] = ledger.filter(regex="_tokens$").sum(axis=1, min_count=4)
    ledger = ledger.join(
        turns.groupby(keys)[["goal_s", "parameter_s", "filter_s"]].sum(min_count=1)
    )
    ledger = ledger.reset_index()
    save_csv(output, "cases", ledger)
    return summarize_usage(ledger, turns, requests)


def summarize_usage(
    ledger: pd.DataFrame, turns: pd.DataFrame, requests: pd.DataFrame
) -> pd.DataFrame:
    """Calculate request and tool metrics at a single reporting scope.

    :param ledger: Scored outcomes and role totals.
    :param turns: Reached turns for these cases.
    :param requests: Model requests from those turns.
    :return: One row per condition and coverage choice.
    """
    rows = []
    keys = ["workflow", "case_id"]
    for workflow, group in ledger.groupby("workflow"):
        t = turns[turns.workflow == workflow]
        q = requests[requests.workflow == workflow]
        for scope in ("observed", "common"):
            cohort = (
                group[group.measured]
                if scope == "observed"
                else group[group.common_case]
            )
            reached = t if scope == "observed" else t[t.common_turn]
            calls = q if scope == "observed" else q[q.common_case]
            execution = calls[calls.role == "execution"]
            plan = calls[calls.role == "planner"]
            passed = cohort.passed.sum()
            tokens = cohort.tokens.sum()
            summary = dict(
                workflow=workflow,
                scope=scope,
                scored=len(group),
                measured=len(cohort),
                passes=passed,
                tokens=tokens,
                tokens_per_pass=tokens / passed if passed else None,
                tokens_per_case=tokens / len(cohort),
                requests_per_case=len(calls) / len(cohort),
                execution_per_case=len(execution) / len(cohort),
                goal_s=cohort.goal_s.sum(min_count=1),
                parameter_s=cohort.parameter_s.sum(min_count=1),
                filter_s=cohort.filter_s.sum(min_count=1),
                **latency(cohort.case_s, "case"),
                **latency(calls.seconds, "request"),
                **latency(plan.seconds, "planner"),
                **latency(execution.seconds, "execution"),
            )
            for role, subset in (("planner", plan), ("execution", execution)):
                for field in ("input_tokens", "output_tokens"):
                    summary[role + "_" + field] = subset[field].sum()
            prompts = execution.merge(reached[keys + ["turn"]], on=keys + ["turn"])
            expected = reached.reference.sum()
            summary.update(
                turns=len(reached),
                ranked_turns=reached.ranking_applied.sum(),
                references=expected,
                prompts=len(prompts),
                mean_per_prompt=prompts.offer_count.mean(),
                empty_prompts=(prompts.offer_count == 0).sum(),
                outside_offer=prompts.outside_offer.sum(),
                tasks=reached.tasks.sum(min_count=1),
                empty_tasks=reached.empty_tasks.sum(min_count=1),
            )
            for stage in ("visible", "ranked", "retained", "offered", "called"):
                summary[stage + "_mean"] = reached[stage].mean()
                summary[stage + "_empty"] = (reached[stage] == 0).sum()
                hits = reached[stage + "_hits"].sum()
                summary[stage + "_hits"] = hits
                summary[stage + "_recall_pct"] = 100 * hits / expected
            rows.append(summary)
    return pd.DataFrame(rows)
