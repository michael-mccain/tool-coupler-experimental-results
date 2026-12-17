"""Build de-identified execution evidence from the reviewed score owners."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from hpc import pilot
from hpc.pilot_trace import read_steps, trace_case
from hpc.retrieval_metrics import read_journal
from nonlp_analysis.execution import inventory
from nonlp_analysis.resources import account, usage


def fingerprint(value: object) -> str:
    """Compare serialized observations without retaining their contents.

    :param value: Literal argument text or simulator state.
    :return: SHA-256 of the canonical JSON.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def safe_calls(calls: list) -> list:
    """Remove argument values from the ordered decoded calls.

    :param calls: BFCL call strings.
    :return: Name and argument fingerprint pairs.
    """
    result = []
    for call in calls:
        name, _, args = call.partition("(")
        if not re.fullmatch(r"[\w.-]+", name):
            name = "invalid"
        result.append((name, fingerprint(args)))
    return result


def compact(row: dict, trace: dict, workflow: str) -> list:
    """Preserve request boundaries and turn-level retrieval decisions.

    :param row: Official result with inference logs.
    :param trace: Generating sidecar, empty for native A.
    :param workflow: Condition identifier.
    :return: Reached turns, without prompts, state values or responses.
    """
    logs = row["inference_log"]
    states = [fingerprint(x) if x else None for x in logs if isinstance(x, list)]
    queries = [x for x in logs if isinstance(x, dict) and "begin_of_turn_query" in x]
    turns = []
    for i, responses in enumerate(row["result"]):
        steps = read_steps(queries[i], responses)
        requests = []
        for j, step in enumerate(steps):
            requests.append(
                {
                    "offers": step["prompt_tools"],
                    "calls": safe_calls(step["calls"]),
                    "error": bool(step["decode_error"]),
                    "forced": step["forced"],
                    "input_tokens": row["input_token_count"][i][j],
                    "output_tokens": row["output_token_count"][i][j],
                    "seconds": row["latency"][i][j],
                }
            )
        turn: dict = {
            "requests": requests,
            "before": states[i] if i < len(states) else None,
            "after": states[i + 1] if i + 1 < len(states) else None,
        }
        if workflow != "A":
            item = trace["turns"][i]
            lookup = item.get("lookup", {})
            names = lookup.get("names", [])
            rank = item.get("shortlist", {})
            filt = item.get("input_filter") or {}
            planner = item.get("planner")
            turn.update(
                visible=names,
                released=item.get("released", []),
                ranked=sorted(
                    {names[k] for task in rank.get("ranked_indices", []) for k in task}
                ),
                retained=[names[k] for k in rank.get("indices", [])],
                empty_tasks=sum(not task for task in rank.get("task_indices", [])),
                tasks=len(rank.get("task_indices", [])),
                planner={
                    k: planner[k] for k in ("input_tokens", "output_tokens", "seconds")
                }
                if planner
                else None,
                goal_s=lookup.get("seconds"),
                parameter_s=filt.get("lookup_seconds"),
                filter_s=filt.get("filter_seconds"),
                goals=lookup.get("goals_sha256"),
                hierarchy=lookup.get("hierarchy"),
                inputs=filt.get("graph_sha256"),
            )
        turns.append(turn)
    return turns


def jev_events(folder: Path) -> list:
    """Extract request-level usage, including partial attempts and retries.

    :param folder: One allocation's measurements.
    :return: Public Jev request records with source IDs for reuse.
    """
    journal = folder / "jev.jsonl"
    events = []
    if journal.exists():
        for requests in read_journal(journal).values():
            for event in requests:
                events.append((event["current"], event))
    else:
        records = {}
        for path in sorted(folder.glob("*.json")):
            record = json.loads(path.read_text())
            case = record["case"]
            if case not in records or path.name == case + ".json":
                records[case] = record
        for case, record in records.items():
            for turn in record["turns"]:
                for stage in ("shortlist", "jev_failure"):
                    for index, task in enumerate(
                        turn.get(stage, {}).get("measurements", [])
                    ):
                        for event in task["attempts"]:
                            events.append(
                                (
                                    {"case": case, "turn": turn["turn"], "task": index},
                                    event,
                                )
                            )
    result = []
    for current, event in events:
        source = event.get("source", {})
        result.append(
            dict(
                case_id=current["case"],
                turn=current["turn"],
                task=current["task"],
                source_workflow=source.get("workflow"),
                source_case=source.get("case"),
                source_job=source.get("attempt"),
                source_turn=source.get("turn"),
                **{
                    k: event.get(k)
                    for k in (
                        "first",
                        "retry",
                        "cache",
                        "status",
                        "seconds",
                        "lookup_seconds",
                        "throttle_seconds",
                        "input_tokens",
                        "output_tokens",
                        "consumed_usd",
                        "model",
                        "provider",
                        "request_key",
                    )
                },
            )
        )
    return result


def cohort() -> pd.DataFrame:
    """Validate sibling IDs using declarations, user turns and reference calls.

    :return: One row per BFCL ID with category and scenario family.
    """
    truth = pilot.load_truth()
    rows = {}
    base = {}
    for category, ids in pilot.manifest().items():
        path = pilot.DATA / f"BFCL_v4_{category}.json"
        with path.open() as stream:
            cases = {row["id"]: row for row in map(json.loads, stream)}
        for family, case in enumerate(ids):
            item = cases[case]
            if category == pilot.CATEGORIES[0]:
                base[family] = item
            original = base[family]
            shared = any(turn in original["question"] for turn in item["question"])
            calls = [turn for turn in truth[case] if turn]
            same_calls = calls == [turn for turn in truth[original["id"]] if turn]
            if item["involved_classes"] != original["involved_classes"] or not (
                shared or (calls and same_calls)
            ):
                raise ValueError("Unverified scenario family for " + case)
            rows[case] = (category, family)
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=["category", "family"])
    return frame.rename_axis("case_id")


def read_workflow(
    folder: Path, workflow: str, truth: dict, cases: list[str]
) -> dict:
    """Join final BFCL scores to each case's original measurement.

    :param folder: Raw workflow directory.
    :param workflow: Condition name.
    :param truth: Ordered reference calls by case.
    :param cases: Expected scored IDs.
    :return: Validated case measurements and pass indicators.
    """
    failures = pilot.read_scores(folder / "score", cases)
    owners = {}
    if workflow != "A":
        owners = json.loads((folder / "owners.json").read_text())
        if set(owners) != set(cases):
            raise ValueError("Incomplete attempt ownership for " + workflow)
    observations = {}
    for row in pilot.results(folder):
        case = row["id"]
        passed = failures[case] is None
        trace = {}
        measured = isinstance(row["result"], list)
        if measured and owners:
            path = folder / "attempts" / owners[case] / "measurements"
            trace = json.loads((path / (case + ".json")).read_text())
            if (
                trace["case"] != case
                or trace["attempt"] != owners[case]
                or trace.get("workflow", "E-Atomic") != workflow
            ):
                raise ValueError("Wrong trace owner for " + case)
            trace_case(trace, row, truth[case][:len(row["result"])])
        if passed and not measured:
            raise ValueError("Missing successful trace for " + case)
        observations[case] = {
            "passed": int(passed),
            "case_s": trace.get("case_seconds"),
            "turns": compact(row, trace, workflow) if measured else None,
        }
    if set(observations) != set(cases):
        raise ValueError("Incomplete result coverage for " + workflow)
    return observations


def prepare_inputs(output: Path) -> pd.DataFrame:
    """Calculate the table inputs from raw scores, requests and tool traces.

    :param output: Temporary working directory.
    :return: Binary scores indexed by BFCL case with scenario family IDs.
    """
    data = Path(__file__).resolve().parents[1] / "data"
    scores = cohort()
    truth = pilot.load_truth()
    records = {}
    costs = []
    for workflow in ["A", *pilot.WORKFLOWS]:
        cases = list(scores.index)
        if workflow == "A":
            folder = data / "native" / "A"
            cases.remove("multi_turn_miss_func_72")
        else:
            group = "no-nlp" if workflow.endswith("-NoNLP") else "filtered"
            folder = data / group / workflow
            # Fees include interrupted attempts and historical cache values.
            events = []
            for attempt in sorted((folder / "attempts").iterdir()):
                events.extend(jev_events(attempt / "measurements"))
            costs.append(dict(workflow=workflow, **account(events)))
        observations = read_workflow(folder, workflow, truth, cases)
        scores[workflow] = pd.Series({k: v["passed"] for k, v in observations.items()})
        for case in sorted(observations):
            records[workflow, case] = observations[case]
    cases_df, turns, requests = inventory(records, output)
    usage(cases_df, turns, requests, output).to_csv(output / "usage.csv", index=False)
    pd.DataFrame(costs).to_csv(output / "costs.csv", index=False)
    return scores
