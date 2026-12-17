"""Explore paired recovery of cases failed by the native BFCL workflow."""

from pathlib import Path

import numpy as np
import pandas as pd

from nonlp_analysis.analysis import (
    RESAMPLES,
    SEED,
    interval,
)
from paper_tables.generate import RETRIEVAL, table


def analyze_recovery(cases: pd.DataFrame) -> pd.DataFrame:
    """Estimate recovery rates on the same native failures.

    :param cases: Validated subset with one row per native failure.
    :return: Workflow rates with pointwise intervals.
    """
    if cases.empty or not cases.A.eq(0).all() or cases[RETRIEVAL].isna().any().any():
        raise ValueError("Recovery requires complete pairs on native failures")
    data = cases.set_index("family")
    families = data.index.nunique()
    draws = np.random.default_rng(SEED).integers(families, size=(RESAMPLES, families))
    metadata = dict(families=families, bootstrap_draws=RESAMPLES, bootstrap_seed=SEED)
    exclusive = data[RETRIEVAL].sum(axis=1).eq(1)
    rates = []
    for workflow in RETRIEVAL:
        recovered = data[workflow]
        low, high = interval(recovered, draws)
        rates.append(
            dict(
                workflow=workflow,
                cases=len(data),
                recovered=recovered.sum(),
                exclusive=recovered[exclusive].sum(),
                recovery_pct=100 * recovered.mean(),
                low_pct=low,
                high_pct=high,
                **metadata,
            )
        )

    return pd.DataFrame(rates)


def recovery_table(rates: pd.DataFrame, distinct: int) -> str:
    """Format workflow recovery rates with scenario-family intervals.

    :param rates: Recovery statistics for each retrieval workflow.
    :param distinct: Cases recovered by at least one workflow.
    :return: Standalone LaTeX table.
    """
    first = rates.iloc[0]
    rows = [
        [
            r.workflow,
            f"{r.recovered}/{r.cases}",
            r.exclusive,
            rf"{r.recovery_pct:.2f}\%",
            f"$[{r.low_pct:.2f}, {r.high_pct:.2f}]$",
        ]
        for r in rates.itertuples()
    ]
    return table(
        "recovery-rates",
        "Recovery of multi-turn cases that native BFCL (A) failed.",
        ["Workflow", "Recovered", "Exclusive", "Recovery rate", r"95\% CI (\%)"],
        rows,
        f"Each workflow was evaluated on the same {first.cases} native failures. "
        f"At least one workflow recovered {distinct} distinct cases. "
        "Exclusive counts the cases recovered by that workflow specifically. "
        "Pointwise intervals use "
        f"{first.bootstrap_draws:,} bootstrap samples of the {first.families} "
        "scenario families represented in this subset. Native A was run once.",
    )


def generate(output: Path, scores: pd.DataFrame) -> None:
    """Write the recovery table.

    :param scores: Validated workflow outcomes by case.
    :param output: Directory for the exploratory results.
    :return: None.
    """
    cases = scores.loc[scores.A.eq(0)].copy()
    cases["recovered_by"] = cases[RETRIEVAL].sum(axis=1)
    rates = analyze_recovery(cases)
    output.mkdir(parents=True, exist_ok=True)
    distinct = cases.recovered_by.gt(0).sum()
    (output / "recovery-rates.tex").write_text(recovery_table(rates, distinct))
