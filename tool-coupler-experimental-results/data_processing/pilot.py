"""Read and verify archived multi-turn results offline."""

import gzip
import json
import re
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "bfcl_eval/data"
WORKFLOWS = tuple(
    f"{rank}-{policy}{suffix}"
    for suffix in ("", "-NoNLP")
    for rank in "DEF"
    for policy in ("Atomic", "Original")
)
CATEGORIES = tuple(
    "multi_turn_" + name
    for name in ("base", "long_context", "miss_func", "miss_param")
)


def manifest(limit: int = 200) -> dict:
    """Check source identity before dividing the cohort by family.

    :param limit: Exclusive upper family index.
    :return: Ordered generation IDs grouped by category.
    """
    groups = {}
    for category in CATEGORIES:
        with (DATA / ("BFCL_v4_" + category + ".json")).open() as stream:
            ids = [json.loads(line)["id"] for line in stream]
        ordered = [f"{category}_{i}" for i in range(200)]
        if sorted(ids) != sorted(ordered):
            raise ValueError("Unexpected BFCL dataset for " + category)
        groups[category] = ordered[:limit]
    return groups


def open_record(path: Path, mode: str = "rt"):
    """Read a compressed or plain campaign file.

    :param path: File path without the optional gzip extension.
    :param mode: Text or binary read mode.
    :return: Open stream.
    """
    if path.exists():
        return path.open(mode)
    return gzip.open(str(path) + ".gz", mode)


def results(root: Path):
    """Stream unique official multi-turn rows without retaining prompt logs.

    :param root: Campaign model directory or archived partial evaluation.
    :return: Iterator of result rows.
    """
    seen = set()
    for category in CATEGORIES:
        path = (
            root
            / "result"
            / ("BFCL_v4_" + category + "_result.json")
        )
        if not path.exists() and not Path(str(path) + ".gz").exists():
            continue
        with open_record(path) as source:
            for line in source:
                row = json.loads(line)
                case = row["id"]
                if case in seen or case.rsplit("_", 1)[0] != category:
                    raise ValueError("Duplicate or misplaced result " + case)
                seen.add(case)
                yield row


def read_scores(folder: Path, cases: list) -> dict:
    """Infer passes only after reconciling BFCL failure rows and totals.

    :param folder: BFCL score directory.
    :param cases: Exact IDs present in scored result files.
    :return: Per-case failure details or None for a pass.
    """
    outcomes = {}
    for category in CATEGORIES:
        ids = {case for case in cases if case.rsplit("_", 1)[0] == category}
        if not ids:
            continue
        path = (
            folder
            / ("BFCL_v4_" + category + "_score.json")
        )
        with open_record(path) as source:
            summary = json.loads(next(source))
            failures = {}
            for line in source:
                row = json.loads(line)
                case = row["id"]
                if (
                    case in failures
                    or case not in ids
                    or row["valid"] is not False
                ):
                    raise ValueError("Unexpected failure row " + case)
                error = row["error"]
                match = re.search(
                    r"\bturn (\d+)", str(error.get("error_message", ""))
                )
                failures[case] = {
                    "type": error.get("error_type"),
                    "turn": error.get(
                        "turn_index", int(match[1]) if match else None
                    ),
                }
        if summary["total_count"] != len(ids) or summary[
            "correct_count"
        ] != len(ids) - len(failures):
            raise ValueError("Inconsistent score totals for " + category)
        outcomes.update({case: failures.get(case) for case in ids})
    return outcomes


def load_truth() -> dict:
    """Read offline answers only after generation.

    :return: Ordered reference calls by case.
    """
    truth = {}
    for category in CATEGORIES:
        path = DATA / "possible_answer" / ("BFCL_v4_" + category + ".json")
        with open_record(path) as source:
            for line in source:
                row = json.loads(line)
                truth[row["id"]] = row["ground_truth"]
    return truth
