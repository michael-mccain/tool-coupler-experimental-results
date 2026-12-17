"""Reconcile observed execution and reference tools on matching BFCL turns."""

import gzip
import json
from pathlib import Path

import pandas as pd

from hpc import pilot


def stages(turn: dict, reference: list, released: list) -> dict:
    """Pool tools within a turn and keep invocation order for comparisons.

    :param turn: Reached execution turn.
    :param reference: BFCL tool names including repeats.
    :param released: Cumulative native declarations added through messages.
    :return: Stage lists, including tools excluded by input filtering.
    """
    requests = turn["requests"]
    offers = {name for q in requests for name in q["offers"]}
    calls = [call for q in requests for call in q["calls"]]
    if "visible" not in turn:
        offers.update(released)
    visible = turn.get("visible", sorted(offers))
    ranked = turn.get("ranked", [])
    retained = turn.get("retained", [])
    if not turn.get("tasks") and offers == set(visible):
        ranked = retained = visible
    return {
        "visible": sorted(set(visible)),
        "ranked": ranked,
        "retained": retained,
        "excluded": sorted(set(ranked) - set(retained)),
        "offered": sorted(offers),
        "reference": sorted(set(reference)),
        "called": [c[0] for c in calls],
        "calls": calls,
    }


def save_csv(output: Path, name: str, table: pd.DataFrame) -> None:
    """Compress large CSVs deterministically.

    :param output: Report directory.
    :param name: Table stem.
    :param table: Public measurements.
    :return: None.
    """
    table = table.copy(deep=False)
    for col in (
        "released",
        "call_sequence",
        "argument_ids",
        "reference_sequence",
        "tools",
        "calls",
    ):
        if col in table and table[col].dtype == object:
            table[col] = table[col].map(
                lambda v: json.dumps(v) if isinstance(v, list) else v
            )
    raw = table.to_csv(index=False, lineterminator="\n").encode()
    (output / (name + ".csv.gz")).write_bytes(
        gzip.compress(raw, compresslevel=3, mtime=0)
    )


def inventory(records: dict, output: Path) -> tuple:
    """Join ordered request and stage evidence to every expected turn.

    :param records: Public scored observations.
    :param output: Directory for detailed tables.
    :return: Case, reached turn and request tables.
    """
    truth = pilot.load_truth()
    with (pilot.DATA / "BFCL_v4_multi_turn_miss_func.json").open() as stream:
        releases = {v["id"]: v["missed_function"] for v in map(json.loads, stream)}
    cases, turns, requests, tools = [], [], [], []
    for (workflow, case), row in records.items():
        key = {
            "workflow": workflow,
            "case_id": case,
            "category": case.rsplit("_", 1)[0],
        }
        observed = row["turns"] or []
        cases.append(
            dict(
                **key,
                **{k: v for k, v in row.items() if k != "turns"},
                measured=row["turns"] is not None,
                expected=len(truth[case]),
                reached=len(observed),
            )
        )
        released = []
        for i, reference in enumerate(truth[case]):
            identity = dict(**key, turn=i)
            if i >= len(observed):
                turns.append(
                    dict(
                        **identity,
                        status="unreached" if row["turns"] is not None else "missing",
                    )
                )
                continue
            released.extend(releases.get(case, {}).get(str(i), []))
            t = observed[i]
            names = [c.partition("(")[0] for c in reference]
            sets = stages(t, names, released)
            detail = {
                k: v
                for k, v in t.items()
                if k
                not in (
                    "planner",
                    "requests",
                    "visible",
                    "ranked",
                    "retained",
                    "released",
                )
            }
            detail.update(
                status="reached",
                ranking_applied=bool(t.get("tasks")),
                released=t.get("released", releases.get(case, {}).get(str(i), [])),
                call_sequence=sets["called"],
                argument_ids=[arg for _, arg in sets["calls"]],
                reference_sequence=names,
                order_matches=names == sets["called"],
            )
            for field in (
                "visible",
                "ranked",
                "retained",
                "offered",
                "called",
                "reference",
            ):
                distinct = set(sets[field])
                detail[field] = len(distinct)
                detail[field + "_hits"] = len(distinct.intersection(sets["reference"]))
            turns.append(dict(**identity, **detail))
            for name in sorted(set(names + sets["called"])):
                tools.append(
                    dict(
                        **identity,
                        tool=name,
                        reference_calls=names.count(name),
                        calls=sets["called"].count(name),
                        **{
                            field: name in sets[field]
                            for field in (
                                "visible",
                                "ranked",
                                "retained",
                                "offered",
                                "excluded",
                            )
                        },
                    )
                )
            if t.get("planner"):
                requests.append(
                    dict(**identity, role="planner", request=0, **t["planner"])
                )
            for j, q in enumerate(t["requests"]):
                offered = sorted(
                    set(q["offers"] + (released if workflow == "A" else []))
                )
                requests.append(
                    dict(
                        **identity,
                        role="execution",
                        request=j,
                        **{k: v for k, v in q.items() if k not in ("offers", "calls")},
                        tools=offered,
                        offer_count=len(offered),
                        calls=[c[0] for c in q["calls"]],
                        outside_offer=sum(c[0] not in offered for c in q["calls"]),
                    )
                )
    save_csv(output, "tools", pd.DataFrame(tools))
    case_df = pd.DataFrame(cases)
    turn_df = pd.DataFrame(turns)
    req_df = pd.DataFrame(requests)
    common = case_df[case_df.measured].groupby("case_id").size()
    for frame in (case_df, turn_df, req_df):
        frame["common_case"] = frame.case_id.isin(common[common == 13].index)
    reached = turn_df.status == "reached"
    turn_df["common_turn"] = (
        reached.groupby([turn_df.case_id, turn_df.turn]).transform("sum") == 13
    )
    return case_df, turn_df[reached], req_df
