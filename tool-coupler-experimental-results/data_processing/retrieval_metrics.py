"""Compute candidate coverage offline after native BFCL scoring."""

import json
from pathlib import Path


def skips_input_stages(record: dict) -> bool:
    """Confirm the NoNLP settings and explicit skips, including releases.

    :param record: Retrieval sidecar for one BFCL case.
    :return: Whether extraction and input filtering were disabled together.
    """
    if not record.get("workflow", "").endswith("-NoNLP"):
        return False
    if (
        record.get("extract") is not False
        or record.get("filter_inputs") is not False
        or not isinstance(record.get("jev_cache"), bool)
    ):
        raise ValueError("Missing or inconsistent NoNLP settings")
    for turn in record["turns"]:
        if any(
            key not in turn or turn[key] is not None
            for key in ("extraction", "input_filter")
        ):
            raise ValueError("Expected explicit NoNLP stage skips")
        selection = turn.get("shortlist")
        if selection is None:
            continue
        ranked = selection.get("ranked_indices")
        if not ranked or ranked != selection.get("task_indices"):
            raise ValueError("NoNLP must retain all ranked tools in order")
        union = list(dict.fromkeys(i for row in ranked for i in row))
        if selection.get("indices") != union:
            raise ValueError("NoNLP coverage differs from ranked candidates")
    return True


def read_journal(path: Path) -> dict:
    """Collapse pending and completed writes into one event per HTTP call or hit.

    :param path: Append-only file under one allocation's measurements.
    :return: Ordered events grouped by case, including unfinished calls.
    """
    events: dict = {}
    grouped: dict = {}
    with path.open() as stream:
        for line in stream:
            # The writer fsyncs a complete pending line before making the call.
            # A torn completion therefore leaves an unknown fee, never zero.
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            key = event["event"]
            current = event["current"]
            if current["attempt"] != path.parent.parent.name:
                raise ValueError("Wrong Jev journal owner")
            if key in events:
                prior = events[key]
                if prior == event:
                    continue
                if (
                    "status" in prior
                    or "status" not in event
                    or any(
                        event[field] != value
                        for field, value in prior.items()
                        if value is not None
                    )
                ):
                    raise ValueError("Conflicting Jev journal events")
            events[key] = event
    for event in events.values():
        grouped.setdefault(event["current"]["case"], []).append(event)
    return grouped
