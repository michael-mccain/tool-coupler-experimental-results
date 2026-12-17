"""Reconcile retrieval sidecars with visible BFCL logs after generation."""

import json
from collections import Counter

from hpc.pilot import WORKFLOWS
from hpc.retrieval_metrics import skips_input_stages


def validate_ranking(
    turn: dict,
    successful: set,
    stopped: bool,
    original: bool = False,
    mode: str = "E",
    no_nlp: bool = False,
) -> list:
    """Verify Jev ranking and reconstruct the requests due after a release.

    :param turn: One measured ranking or unranked turn.
    :param no_nlp: Whether skips_input_stages verified unfiltered rankings.
    :param mode: Expected Jev condition from the workflow.
    :param original: Verify a fixed offer on every native request.
    :param stopped: Whether BFCL stopped this turn at the step limit.
    :param successful: Previously successful positions in the current plan.
    :return: Ordered positions eligible for execution.
    """
    selection = turn.get("shortlist")
    if not selection:
        if turn.get("lookup", {}).get("names") and not turn.get(
            "planner", {}
        ).get("error"):
            if "released" not in turn:
                raise ValueError("Missing Jev ranking")
        return []
    lookup = turn["lookup"]
    names = lookup["names"]
    inputs = turn.get("input_filter")
    tasks = selection["tasks"]
    if (
        selection["mode"] != mode
        or bool(lookup.get("hierarchy")) != (mode == "F")
        or (mode == "D" and any(lookup["goals"]))
        or selection["threshold"] != 0.30
        or len(lookup["goals"]) != len(names)
        or not tasks
        or any(
            len(selection[key]) != len(tasks)
            for key in (
                "ranked_indices",
                "task_indices",
                "measurements",
                "raw_scores",
                "scores",
            )
        )
    ):
        raise ValueError("Invalid Jev settings, graph or task coverage")
    pending = []
    for i, kept in enumerate(selection["task_indices"]):
        raw = selection["raw_scores"][i]
        scores = selection["scores"][i]
        usage = selection["measurements"][i]
        ranked = sorted(
            (j for j, s in enumerate(scores) if s >= 0.30),
            key=scores.__getitem__,
            reverse=True,
        )
        if not no_nlp and (
            not isinstance(inputs, dict)
            or kept
            != [j for j in ranked if str(j) not in inputs["rejected_types"]]
            or any(str(j) not in inputs["required_types"] for j in ranked)
        ):
            raise ValueError("Inconsistent input filter measurements")
        attempts = usage["attempts"]
        if (
            len(raw) != len(names)
            or scores != [v / 2 for v in raw]
            or ranked != selection["ranked_indices"][i]
            or usage["pairs"] != len(names)
            or any(
                a["model"] != "typesafe/jev-1.14-20261014"
                for a in attempts
                if a["status"] == 200
            )
            or sum(a["count"] for a in attempts if a["status"] == 200)
            != len(names)
        ):
            raise ValueError("Inconsistent Jev or input filter measurements")
        if kept and i not in successful:
            pending.append(i)
    if original:
        if (
            len(tasks) != 1
            or not turn["evaluated"]
            or turn["successful_tasks"]
        ):
            raise ValueError("Expected one original request and native steps")
        pending = [0] * len(turn["evaluated"])
    elif stopped:
        pending = pending[: len(turn["evaluated"])]
    offers = [
        [names[j] for j in selection["task_indices"][i]] for i in pending
    ]
    if (
        turn.get("offer_tasks", []) != pending
        or turn.get("offered", []) != offers
        or len(turn["evaluated"]) != len(pending)
        or not set(turn["successful_tasks"]) <= set(pending)
    ):
        raise ValueError("Offer mismatch")
    return pending


def read_steps(log: dict, responses: list) -> list:
    """Extract one decoded batch per request without inspecting state logs.

    :param log: Native inference log for one turn.
    :param responses: Official responses in request order.
    :return: Calls, observed outputs and decoding errors by step.
    """
    steps = []
    for i, response in enumerate(responses):
        events = log[f"step_{i}"]
        assistant = [e["content"] for e in events if e["role"] == "assistant"]
        decoded = [e for e in events if e["role"] == "handler_log"]
        if assistant != [response] or not decoded:
            raise ValueError("Incomplete native request trace")
        prompts = [
            e["content"]["formatted_prompt"]
            for e in events
            if e["role"] == "inference_input"
        ]
        if len(prompts) != 1:
            raise ValueError("Missing formatted request")
        block = prompts[0].partition("<tools>\n")[2].partition("\n</tools>")[0]
        steps.append(
            {
                "prompt_tools": [
                    json.loads(line)["name"] for line in block.splitlines()
                ],
                "forced": any(
                    "Model has been forced to quit" in e["content"]
                    for e in decoded
                ),
                "calls": decoded[0].get("model_response_decoded") or [],
                "decode_error": decoded[0].get("error"),
                "outputs": [
                    e["content"] for e in events if e["role"] == "tool"
                ],
            }
        )
    return steps


def trace_case(record: dict, row: dict, truth: list) -> tuple:
    """Join actual offers to native requests and count distinct tools per turn.

    :param record: Jev retrieval sidecar.
    :param row: Native result with input logs.
    :param truth: Offline reference calls in original BFCL turn order.
    :return: Turn diagnostics and ordered per-task evidence.
    """
    logs = [
        item
        for item in row["inference_log"]
        if isinstance(item, dict) and "begin_of_turn_query" in item
    ]
    if (
        record["case"] != row["id"]
        or len(record["turns"]) != len(truth)
        or len(logs) != len(truth)
        or len(row["result"]) != len(truth)
    ):
        raise ValueError("Incomplete turn coverage for " + row["id"])
    turns: list = []
    tasks = []
    successful: set = set()
    plan = []
    nouns = []
    plan_turn = -1
    workflow = record.get("workflow", "E-Atomic")
    if workflow not in WORKFLOWS:
        raise ValueError(f"Unknown pilot workflow {workflow}")
    no_nlp = skips_input_stages(record)
    mode, policy = workflow.split("-")[:2]
    original = policy == "Original"
    for i, turn in enumerate(record["turns"]):
        names = turn.get("lookup", {}).get("names", [])
        if "released" in turn:
            if names != turns[-1]["visible"] + turn["released"]:
                raise ValueError("Release does not match visible tools")
        else:
            successful.clear()
            plan_turn = i
            if not no_nlp:
                nouns = turn.get("extraction", {}).get("nouns", [])
            plan = turn.get("planner", {}).get("tasks", [])
            if original:
                plan = [logs[i]["begin_of_turn_query"][-1]["content"]]
            if names and (
                "extraction" not in turn
                or (not original and "planner" not in turn)
            ):
                raise ValueError("Missing planning evidence")
        selection = turn.get("shortlist", {})
        if original and (
            "planner" in turn or not names and any(turn.get("offered", []))
        ):
            raise ValueError("Unexpected plan or tools for Original")
        if (
            turn["turn"] != i
            or selection.get("tasks", []) != (plan if names else [])
            or len(turn["evaluated"]) != len(row["result"][i])
        ):
            raise ValueError("Plan or step mismatch")
        steps = read_steps(logs[i], row["result"][i])
        pending = validate_ranking(
            turn,
            successful,
            any(step["forced"] for step in steps),
            original,
            mode,
            no_nlp,
        )
        offers = [step["prompt_tools"] for step in steps]
        if (selection or original) and offers != turn.get("offered", []):
            raise ValueError("Formatted prompt differs from recorded offer")
        if not selection:
            turn = dict(turn, offered=offers)
        key = dict(case=row["id"], turn=i, plan_turn=plan_turn)
        if no_nlp:
            key.update(extraction_skipped=True, input_filter_skipped=True)
        if original and not steps:
            raise ValueError("Missing native request for Original")
        if original:
            ranked = [
                names[j] for j in selection.get("ranked_indices", [[]])[0]
            ]
            for index, step in enumerate(steps):
                tasks.append(
                    dict(
                        key,
                        task=0,
                        action=plan[0],
                        request=index,
                        ranked=ranked,
                        filtered=offers[index],
                        offered=offers[index],
                        status="native",
                        **step,
                    )
                )
        else:
            tasks.extend(task_rows(key, turn, pending, steps, successful))
        successful.update(turn.get("successful_tasks", []))
        turns.append(turn_row(key, turn, steps, truth[i], nouns))
    return turns, tasks


def task_rows(
    key: dict, turn: dict, pending: list, steps: list, successful: set
) -> list:
    """Attach actual request evidence to the original plan positions.

    :param key: Case, turn and plan identity.
    :param turn: Retrieval measurements.
    :param successful: Already completed positions before this turn.
    :param pending: Requested plan positions.
    :param steps: Decoded batches.
    :return: Task records including skipped tasks.
    """
    selection = turn.get("shortlist", {})
    plan = selection.get("tasks", [])
    names = turn.get("lookup", {}).get("names", [])
    tasks = []
    for j, task in enumerate(plan):
        kept = selection["task_indices"][j]
        request = pending.index(j) if j in pending else None
        status = "empty" if not kept else "not reached"
        if j in successful:
            status = "already successful"
        tasks.append(
            dict(
                key,
                task=j,
                action=task,
                request=request,
                ranked=[names[k] for k in selection["ranked_indices"][j]],
                filtered=[names[k] for k in kept],
                offered=(
                    turn["offered"][request] if request is not None else []
                ),
                status="requested" if request is not None else status,
                successful=j in turn["successful_tasks"],
                **(steps[request] if request is not None else {}),
            )
        )
    return tasks


def turn_row(
    key: dict, turn: dict, steps: list, reference: list, nouns: list
) -> dict:
    """Compare per-turn tool coverage without inferring task alignment.

    :param key: Case, turn and plan identity.
    :param turn: Retrieval measurements.
    :param steps: Decoded request batches.
    :param reference: Offline calls for the turn.
    :param nouns: Extracted terms from the latest user request.
    :return: Stage coverage and discrepancy flags.
    """
    names = turn.get("lookup", {}).get("names", [])
    selection = turn.get("shortlist", {})
    calls = [c for step in steps for c in step["calls"]]
    expected = Counter(c.split("(", 1)[0] for c in reference)
    actual = Counter(c.split("(", 1)[0] for c in calls)
    stages = {
        "visible": names,
        "ranked": [
            names[k]
            for indices in selection.get("ranked_indices", [])
            for k in indices
        ],
        "filtered": [
            names[k]
            for indices in selection.get("task_indices", [])
            for k in indices
        ],
        "offered": [
            name for offer in turn.get("offered", []) for name in offer
        ],
        "called": list(actual),
    }
    # Literal argument evidence is only a flag for review. BFCL allows
    # equivalent responses and scores the observed execution.
    expected_args = Counter(
        c.partition("(") for c in reference if c.split("(", 1)[0] in actual
    )
    actual_args = Counter(
        c.partition("(") for c in calls if c.split("(", 1)[0] in expected
    )
    lookup = turn.get("lookup", {})
    inputs = turn.get("input_filter") or {}
    skipped = not names or selection.get("mode") == "D"
    evidence = dict(
        key,
        arguments_differ=expected_args != actual_args,
        visible=names,
        actual_offers=turn.get("offered", []),
        outside_offers=[
            call.partition("(")[0]
            for step in steps
            for call in step["calls"]
            if call.partition("(")[0] not in step["prompt_tools"]
        ],
        nouns=nouns,
        goal_lookup_skipped=skipped,
        missing_goals=(
            []
            if skipped
            else [
                n for n, g in zip(names, lookup.get("goals", [])) if g is None
            ]
        ),
        fallback=[names[j] for j in inputs.get("fallback_indices", [])],
        graph_error=inputs.get("graph_error"),
        rejected_types={
            names[int(k)]: v
            for k, v in inputs.get("rejected_types", {}).items()
        },
        released=turn.get("released", []),
        unranked=not selection,
        planner_error=turn.get("planner", {}).get("error"),
        reference=reference,
        calls=calls,
        reference_tools=len(expected),
        missing_calls=list((expected - actual).elements()),
        extra_calls=list((actual - expected).elements()),
        repeated=any(n > 1 for n in expected.values()),
        no_call_violation=not expected and bool(actual),
    )
    for stage, tools in stages.items():
        evidence[stage + "_hits"] = len(set(tools) & set(expected))
        evidence[stage + "_missing"] = sorted(set(expected) - set(tools))
    return evidence
