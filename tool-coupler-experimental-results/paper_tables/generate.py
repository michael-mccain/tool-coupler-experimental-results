"""Generate manuscript tables from the public BFCL comparison ledgers."""

import json
from pathlib import Path

import pandas as pd

FILTERED = [f"{rank}-{policy}" for policy in ("Atomic", "Original") for rank in "DEF"]
RETRIEVAL = FILTERED + [w + "-NoNLP" for w in FILTERED]
ORDER = ["A", *RETRIEVAL]
NA = "---"


def regressions(results: Path) -> pd.DataFrame:
    """Count distinct native regressions with missing reference tools.

    :param results: Temporary workflow measurements.
    :return: One row per retrieval workflow, with overlapping stage counts.
    """
    cases = pd.read_csv(results / "cases.csv.gz")
    tools = pd.read_csv(results / "tools.csv.gz")
    native = cases[(cases.workflow == "A") & (cases.passed == 1)]
    failures = cases[(cases.passed == 0) & cases.case_id.isin(native.case_id)]
    keys = ["case_id", "turn", "tool"]
    reference = tools[
        (tools.reference_calls > 0) & (tools.calls > 0) & (tools.workflow == "A")
    ]
    missing = tools[(tools.calls == 0) & ~tools.offered].merge(
        reference[keys], on=keys, validate="many_to_one"
    )
    rows = []
    for name in sorted(RETRIEVAL, key=lambda w: (w.endswith("-NoNLP"), w)):
        group = failures[failures.workflow == name]
        observed = group[group.measured & (group.reached == group.expected)]
        lost = missing[
            (missing.workflow == name) & missing.case_id.isin(observed.case_id)
        ]
        count = lost.case_id.nunique()
        rows.append(
            {
                "workflow": name,
                "total": len(group),
                "analyzed": len(observed),
                "excluded_cases": len(group) - len(observed),
                "missing": count,
                "missing_pct": 100 * count / len(observed),
                "filter_enabled": name in FILTERED,
                "input_filter": lost[lost.excluded].case_id.nunique(),
                "ranking": lost[lost.visible & ~lost.ranked].case_id.nunique(),
                "retained_but_unoffered": lost[lost.retained].case_id.nunique(),
            }
        )
    return pd.DataFrame(rows).set_index("workflow")


def table(
    label: str,
    title: str,
    headers: list[str],
    rows: list,
    note: str,
    *,
    compact: bool = False,
) -> str:
    """Render a self-contained float with a scoped note.

    :param label: Unique table identifier.
    :param title: Caption text.
    :param headers: Column labels, with optional manual line breaks.
    :param rows: Data grouped by baseline, filtered and ablated workflows.
    :param note: Denominators and interpretation.
    :param compact: Use smaller type and spacing for wide tables.
    :return: LaTeX fragment.
    """
    columns = "l" + "c" * (len(headers) - 1)
    lines = [
        r"\begin{table*}[tbp]",
        r"\centering\footnotesize" if compact else r"\centering\small",
        (r"\setlength{\tabcolsep}{2.5pt}" if compact else r"\setlength{\tabcolsep}{4pt}")
        + r"\renewcommand{\arraystretch}{1.15}",
        r"\caption{" + title + "}",
        r"\label{tab:bfcl-" + label + "}",
        r"\begin{tabular}{" + columns + "}",
        r"\hline",
        " & ".join(r"\shortstack{" + h + "}" for h in headers) + r" \\",
        r"\hline",
    ]
    for i, row in enumerate(rows):
        if i and row[0] in ("D-Atomic", "D-Atomic-NoNLP"):
            lines.append(r"\hline")
        lines.append(" & ".join(map(str, row)) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}\par\smallskip",
            r"\begin{minipage}{\linewidth}\footnotesize " + note,
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


LATENCY_HEADER = r"Mean cumulative\\inference latency\\per case (s)"


def latency_note(board: pd.DataFrame) -> str:
    """Explain the measurement scope shared by both latency tables.

    :param board: Ranked results with the matched case count.
    :return: LaTeX text for the table note.
    """
    return (
        f"Latency averages the sum of Qwen planning and execution times "
        f"per case over {board.latency_cases.iloc[0]} shared cases. "
        "It excludes retrieval, filtering and tool execution time."
    )


def leaderboard_table(board: pd.DataFrame) -> str:
    """Format the ranked comparison of native and retrieval runs.

    :param board: Ranked multi-turn scores and observed resource totals.
    :return: Standalone LaTeX float.
    """
    rows = []
    for workflow, row in board.iterrows():
        marker = r"$^{*}$" if row.unknown_jev_fees else ""
        rows.append(
            [
                row["rank"],
                "Native A" if workflow == "A" else workflow,
                f"{row.estimated_total_usd:.3f}{marker}",
                rf"{row.multi_turn_pct}\%",
                f"{row.mean_inference_s_per_case:.3f}",
                f"{row.total_tokens / 1e6:.2f}",
            ]
        )
    return table(
        "leaderboard",
        "Multi-turn BFCL leaderboard for Qwen3-4B-Instruct-2507 (FC).",
        [
            "Rank",
            "Workflow",
            r"Est. cost\\(USD)",
            r"Multi-turn\\accuracy",
            LATENCY_HEADER,
            r"Tokens\\(M)",
        ],
        rows,
        "Rank uses mean accuracy across four categories. Ties share a rank. "
        "Native A scored 799 cases and each retrieval workflow scored 800. "
        + latency_note(board)
        + r"\par Estimated cost combines BFCL local inference estimates and Jev "
        "fees. Tokens include Qwen and Jev inputs and outputs in millions. "
        "Each cache hit counts at its original fee and token usage. Qwen traces "
        r"cover 792--800 cases per workflow. $^{*}$ One failed Jev request "
        "lacks fee and token data in each marked workflow.",
        compact=True,
    )


def tools_remaining_table(results: Path) -> str:
    """Compute mean sizes on jointly reached turns.

    :param results: Temporary workflow measurements.
    :return: LaTeX table of available, ranked, retained and offered tools.
    """
    data = pd.read_csv(results / "usage.csv")
    shared = data[data.scope == "common"].set_index("workflow").loc[ORDER]
    if (
        len(shared) != 13
        or (shared[["measured", "turns", "references"]].nunique() != 1).any()
    ):
        raise ValueError("Inconsistent matched cohort")
    first = shared.iloc[0]
    remaining = []
    for w, r in shared.iterrows():
        name = "A (native)" if w == "A" else w
        filtered = w in FILTERED
        reduction = 100 * (1 - r.offered_mean / r.visible_mean)
        remaining.append(
            [
                name,
                f"{r.visible_mean:.2f}",
                f"{r.ranked_mean:.2f}" if w != "A" else NA,
                f"{r.retained_mean:.2f}" if filtered else NA,
                f"{r.offered_mean:.2f}",
                rf"{reduction:.1f}\%" if w != "A" else r"0\%",
            ]
        )
    cohort = (
        f"{first.measured:,} shared cases and {first.turns:,} jointly reached turns."
    )
    return table(
        "tools-remaining",
        "Average number of tools remaining per turn.",
        [
            "Workflow",
            "Available",
            r"After\\Jev",
            r"After input\\filter",
            "Offered",
            "Reduction",
        ],
        remaining,
        cohort
        + " Each tool counts once per turn across all execution prompts. "
        "Reduction is the percentage of available tools omitted from the offer, "
        "computed from unrounded means. Dashes indicate skipped stages.",
    )


def regression_table(counts: pd.DataFrame) -> str:
    """Format missing-tool counts by removal stage.

    :param counts: Native regression counts by workflow.
    :return: LaTeX table of regressions with complete traces.
    """
    rows = []
    ordered = counts.sort_values(["filter_enabled", "analyzed"], ascending=False)
    for w, r in ordered.iterrows():
        rows.append(
            [
                w,
                r.analyzed,
                rf"{r.missing} ({r.missing_pct:.0f}\%)",
                r.input_filter if r.filter_enabled else NA,
                r.ranking,
            ]
        )
    omissions = "".join(
        f" We excluded {n} {w} {'case' if n == 1 else 'cases'} "
        "because the execution trace was incomplete."
        for w, n in counts.excluded_cases.items()
        if n
    )
    return table(
        "regressions",
        "Missing tools in regressions against native BFCL (A).",
        [
            "Workflow",
            r"Regressions\\analyzed",
            r"Cases with a\\missing tool$^{1}$",
            r"Removed by\\input filter",
            r"Removed by\\ranking",
        ],
        rows,
        r"$^{1}$ A regression is a case that native BFCL (A) passed and the "
        "retrieval workflow failed. We count a tool as missing if the BFCL "
        "reference lists it and A called it on the same turn, but the workflow "
        "neither offered it to the model nor called it on that turn. "
        "This suggests the tool may have been needed."
        + omissions
        + r"\par Each column counts distinct cases. Percentages show the share "
        "of analyzed regressions with at least one missing tool. A case can "
        "appear in both removal columns if each stage removed at least one "
        "missing tool. Neither column counts tools the workflow kept but "
        "never offered. A dash means the input filter was disabled.",
    )


def configuration_table() -> str:
    """Render the settings transcribed from archived jobs.

    :return: Model and inference settings in LaTeX.
    """
    data = Path(__file__).resolve().parents[1] / "data"
    settings = []
    for name in ORDER:
        group = "filtered" if name in FILTERED else "no-nlp"
        folder = data / ("native" if name == "A" else group) / name
        lines = (folder / "configuration.txt").read_text().splitlines()
        config = dict(line.split("=", 1) for line in lines)
        model = json.loads((folder / "model-stage.json").read_text())
        if model["model_key"] != config["model"]:
            raise ValueError(f"Model mismatch for {name}")
        settings.append((
            model["huggingface_id"].split("/")[-1],
            config["max_model_len"],
            config["temperature"],
            config["tensor_parallel"],
            config["gpu_memory_utilization"],
            config["threads"],
        ))
    if len(set(settings)) != 1:
        raise ValueError("Inference settings vary across workflows")
    model_name, context, temperature, parallel, memory, threads = settings[0]

    # Runtime values are recorded in excerpts from the three reviewed jobs.
    logs = [path.read_text() for path in data.glob("*/*/attempts/*/inference-settings.txt")]
    for value in (
        "API server version 0.8.5", "dtype=torch.bfloat16", "quantization=None",
        "maxed it out to 0.01", "'top_p': 0.8", "'top_k': 20",
    ):
        if len(logs) != 3 or not all(value in log for log in logs):
            raise ValueError(f"Cannot confirm {value}")
    if not any("max_tokens=4096" in log for log in logs):
        raise ValueError("Missing output limit")
    return table(
        "llm-parameters",
        "Language model and inference settings for multi-turn BFCL.",
        ["Parameter", "Value"],
        [
            ["Model", model_name],
            ["Model size", "4B parameters"],
            ["Inference engine", "vLLM 0.8.5"],
            ["Precision", "BF16"],
            ["Quantization", "None"],
            ["Context window", f"{int(context):,} tokens"],
            ["Maximum output per request", "4,096 tokens"],
            ["Requested temperature", temperature],
            ["Effective temperature", "0.01"],
            ["Top-$p$", "0.8"],
            ["Top-$k$", 20],
            ["Tensor parallel size", parallel],
            ["GPU memory utilization setting", rf"{float(memory) * 100:.0f}\%"],
            ["BFCL inference threads", threads],
        ],
        "BFCL used the function-calling variant. vLLM raised the requested "
        "temperature to 0.01 for numerical stability. The output limit also "
        "depends on the space left in the context window.",
    )
