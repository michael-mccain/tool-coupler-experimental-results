"""Run python generate_tables.py to generate the five BFCL tables offline."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from nonlp_analysis.extract import prepare_inputs
from paper_tables import generate, recovery
from paper_tables.metrics import rank_workflows, workflow_metrics


def generate_tables(output: Path) -> None:
    """Rebuild all five standalone LaTeX tables from the raw campaign.

    :param output: Destination directory, created if needed.
    :return: None.
    """
    with TemporaryDirectory() as directory:
        results = Path(directory)
        scores = prepare_inputs(results)
        counts = generate.regressions(results)
        metrics = workflow_metrics(results, generate.ORDER)
        board = rank_workflows(results, metrics)
        tables = {
            "llm-parameters": generate.configuration_table(),
            "regressions": generate.regression_table(counts),
            "leaderboard": generate.leaderboard_table(board),
            "tools-remaining": generate.tools_remaining_table(results),
        }
    output.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        (output / f"{name}.tex").write_text(content, encoding="utf-8")
    recovery.generate(output, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tables"))
    generate_tables(parser.parse_args().output)
