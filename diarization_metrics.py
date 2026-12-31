"""Dependency-light scoring for reference RTTM and pipeline speaker CSV files."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple


class SpeakerTurn(NamedTuple):
    start: float
    end: float
    speaker: str
    assignable: bool = True


def _turns(values: Iterable[SpeakerTurn], label: str) -> list[SpeakerTurn]:
    result = []
    for index, value in enumerate(values):
        if not isinstance(value, SpeakerTurn):
            raise TypeError(f"{label} turn {index} must be a SpeakerTurn")
        if (
            isinstance(value.start, bool)
            or not isinstance(value.start, (int, float))
            or isinstance(value.end, bool)
            or not isinstance(value.end, (int, float))
            or not math.isfinite(value.start)
            or not math.isfinite(value.end)
            or value.start < 0
            or value.end <= value.start
        ):
            raise ValueError(f"{label} turn {index} must have finite positive duration")
        if not isinstance(value.speaker, str) or not value.speaker.strip():
            raise ValueError(f"{label} turn {index} needs a non-empty speaker label")
        if not isinstance(value.assignable, bool):
            raise TypeError(f"{label} turn {index} assignable flag must be boolean")
        result.append(
            SpeakerTurn(
                float(value.start),
                float(value.end),
                value.speaker.strip(),
                value.assignable,
            )
        )
    return result


def _maximum_weight_mapping(weights: list[list[float]]) -> list[int | None]:
    """Return the globally optimal one-to-one column for each matrix row."""
    rows = len(weights)
    columns = len(weights[0]) if rows else 0
    if not rows:
        return []
    size = max(rows, columns)
    maximum = max((value for row in weights for value in row), default=0.0)
    costs = [
        [
            maximum - (weights[i][j] if i < rows and j < columns else 0.0)
            for j in range(size)
        ]
        for i in range(size)
    ]

    # Hungarian minimum-cost assignment, with zero-weight dummy rows or columns.
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    matching = [0] * (size + 1)
    path = [0] * (size + 1)
    for row in range(1, size + 1):
        matching[0] = row
        column0 = 0
        minimum = [math.inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[column0] = True
            row0 = matching[column0]
            delta = math.inf
            column1 = 0
            for column in range(1, size + 1):
                if used[column]:
                    continue
                current = costs[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minimum[column]:
                    minimum[column] = current
                    path[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(size + 1):
                if used[column]:
                    u[matching[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if matching[column0] == 0:
                break
        while True:
            column1 = path[column0]
            matching[column0] = matching[column1]
            column0 = column1
            if column0 == 0:
                break

    assignment: list[int | None] = [None] * rows
    for column in range(1, size + 1):
        row = matching[column] - 1
        if row < rows and column - 1 < columns and weights[row][column - 1] > 0:
            assignment[row] = column - 1
    return assignment


def _regions(values: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    normalized = []
    for index, (start, end) in enumerate(values):
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
        ):
            raise ValueError(
                f"scoring region {index} must have finite positive duration"
            )
        normalized.append((float(start), float(end)))
    merged = []
    for start, end in sorted(normalized):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def score_diarization(
    reference: Iterable[SpeakerTurn],
    hypothesis: Iterable[SpeakerTurn],
    *,
    collar_seconds: float = 0.0,
    scoring_regions: Iterable[tuple[float, float]] | None = None,
) -> dict[str, object]:
    """Score speaker activity with DER components and optimal label mapping.

    Overlap is included. ``collar_seconds`` is the total excluded width centered
    on each reference start and end boundary. The default scores all boundaries.
    """
    if (
        isinstance(collar_seconds, bool)
        or not isinstance(collar_seconds, (int, float))
        or not math.isfinite(collar_seconds)
        or collar_seconds < 0
    ):
        raise ValueError("collar_seconds must be finite and non-negative")
    reference_turns = _turns(reference, "reference")
    hypothesis_turns = _turns(hypothesis, "hypothesis")
    if not reference_turns:
        raise ValueError("reference must contain at least one speaker turn")
    regions = None if scoring_regions is None else _regions(scoring_regions)
    if regions is not None and not regions:
        raise ValueError("scoring_regions must contain at least one region")

    reference_speakers = sorted({turn.speaker for turn in reference_turns})
    hypothesis_speakers = sorted({turn.speaker for turn in hypothesis_turns})
    assignable_hypothesis_speakers = {
        turn.speaker for turn in hypothesis_turns if turn.assignable
    }
    unassignable_hypothesis_speakers = {
        turn.speaker for turn in hypothesis_turns if not turn.assignable
    }
    mappable_hypothesis_speakers = (
        assignable_hypothesis_speakers - unassignable_hypothesis_speakers
    )
    reference_index = {
        speaker: index for index, speaker in enumerate(reference_speakers)
    }
    hypothesis_index = {
        speaker: index for index, speaker in enumerate(hypothesis_speakers)
    }
    events: dict[float, list[object]] = defaultdict(
        lambda: [defaultdict(int), defaultdict(int), 0, 0]
    )
    reference_boundaries: set[float] = set()
    for turn in reference_turns:
        events[turn.start][0][reference_index[turn.speaker]] += 1
        events[turn.end][0][reference_index[turn.speaker]] -= 1
        reference_boundaries.update((turn.start, turn.end))
    for turn in hypothesis_turns:
        events[turn.start][1][hypothesis_index[turn.speaker]] += 1
        events[turn.end][1][hypothesis_index[turn.speaker]] -= 1
    if regions is not None:
        for start, end in regions:
            events[start][3] += 1
            events[end][3] -= 1
    if collar_seconds:
        half = collar_seconds / 2
        for boundary in reference_boundaries:
            start = max(0.0, boundary - half)
            end = boundary + half
            if end > start:
                events[start][2] += 1
                events[end][2] -= 1

    points = sorted(events)
    reference_counts = [0] * len(reference_speakers)
    hypothesis_counts = [0] * len(hypothesis_speakers)
    excluded = 0
    in_scoring_region = 0
    overlaps = [[0.0] * len(reference_speakers) for _ in hypothesis_speakers]
    scored_intervals: list[tuple[float, float, tuple[int, ...], tuple[int, ...]]] = []
    evaluated_wall_seconds = 0.0
    for point_index, start in enumerate(points[:-1]):
        reference_delta, hypothesis_delta, excluded_delta, region_delta = events[start]
        for speaker, delta in reference_delta.items():
            reference_counts[speaker] += delta
        for speaker, delta in hypothesis_delta.items():
            hypothesis_counts[speaker] += delta
        excluded += excluded_delta
        in_scoring_region += region_delta
        end = points[point_index + 1]
        duration = end - start
        if (
            duration <= 0
            or excluded > 0
            or (regions is not None and in_scoring_region <= 0)
        ):
            continue
        evaluated_wall_seconds += duration
        active_reference = tuple(
            i for i, count in enumerate(reference_counts) if count > 0
        )
        active_hypothesis = tuple(
            i for i, count in enumerate(hypothesis_counts) if count > 0
        )
        if not active_reference and not active_hypothesis:
            continue
        scored_intervals.append((start, end, active_reference, active_hypothesis))
        for hypothesis_speaker in active_hypothesis:
            if (
                hypothesis_speakers[hypothesis_speaker]
                not in mappable_hypothesis_speakers
            ):
                continue
            for reference_speaker in active_reference:
                overlaps[hypothesis_speaker][reference_speaker] += duration

    mapping_indices = _maximum_weight_mapping(overlaps)
    mapping = {
        hypothesis_speakers[index]: reference_speakers[reference_index_value]
        for index, reference_index_value in enumerate(mapping_indices)
        if reference_index_value is not None
        and hypothesis_speakers[index] in mappable_hypothesis_speakers
    }
    missed = false_alarm = confusion = reference_speaker_seconds = 0.0
    unassigned_speaker_seconds = 0.0
    error_intervals: list[dict[str, object]] = []
    for start, end, active_reference, active_hypothesis in scored_intervals:
        duration = end - start
        reference_count = len(active_reference)
        hypothesis_count = len(active_hypothesis)
        reference_speaker_seconds += reference_count * duration
        unassigned_speaker_seconds += (
            sum(
                hypothesis_speakers[speaker] in unassignable_hypothesis_speakers
                for speaker in active_hypothesis
            )
            * duration
        )
        missed_here = max(0, reference_count - hypothesis_count) * duration
        false_alarm_here = max(0, hypothesis_count - reference_count) * duration
        missed += missed_here
        false_alarm += false_alarm_here
        active_reference_set = set(active_reference)
        correct = sum(
            mapping_indices[speaker] in active_reference_set
            for speaker in active_hypothesis
            if mapping_indices[speaker] is not None
        )
        confusion_here = max(0, min(reference_count, hypothesis_count) - correct) * duration
        confusion += confusion_here
        if missed_here or false_alarm_here or confusion_here:
            error_intervals.append(
                {
                    "start_seconds": start,
                    "end_seconds": end,
                    "reference_speakers": [reference_speakers[i] for i in active_reference],
                    "hypothesis_speakers": [hypothesis_speakers[i] for i in active_hypothesis],
                    "mapped_hypothesis_speakers": [
                        mapping.get(hypothesis_speakers[i]) for i in active_hypothesis
                    ],
                    "missed_speaker_seconds": missed_here,
                    "false_alarm_speaker_seconds": false_alarm_here,
                    "speaker_confusion_seconds": confusion_here,
                }
            )

    if reference_speaker_seconds <= 0:
        raise ValueError(
            "reference has no scored speaker time after applying the collar"
        )
    error_seconds = missed + false_alarm + confusion
    return {
        "metric": "diarization_error_rate",
        "der": error_seconds / reference_speaker_seconds,
        "der_percent": error_seconds / reference_speaker_seconds * 100,
        "missed_speaker_seconds": missed,
        "false_alarm_speaker_seconds": false_alarm,
        "speaker_confusion_seconds": confusion,
        "error_intervals": error_intervals,
        "unassigned_hypothesis_speaker_seconds": unassigned_speaker_seconds,
        "reference_speaker_seconds": reference_speaker_seconds,
        "evaluated_wall_seconds": evaluated_wall_seconds,
        "reference_turns": len(reference_turns),
        "hypothesis_turns": len(hypothesis_turns),
        "speaker_mapping": mapping,
        "reference_speakers": len(reference_speakers),
        "hypothesis_speakers": len(hypothesis_speakers),
        "collar_seconds": float(collar_seconds),
        "overlap_scored": True,
        "scoring_regions": regions,
    }


def read_rttm(
    path: str | Path, *, uri: str | None = None, channel: str | None = None
) -> list[SpeakerTurn]:
    """Read SPEAKER records from a standard ten-field RTTM file."""
    turns = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    uris = set()
    channels = set()
    for line_number, line in enumerate(lines, 1):
        fields = line.split()
        if not fields:
            continue
        if fields[0] != "SPEAKER":
            continue
        if len(fields) != 10:
            raise ValueError(f"RTTM line {line_number} must have ten fields")
        uris.add(fields[1])
        if uri is not None and fields[1] != uri:
            continue
        channels.add(fields[2])
        if channel is not None and fields[2] != channel:
            continue
        try:
            start = float(fields[3])
            duration = float(fields[4])
        except ValueError as error:
            raise ValueError(
                f"RTTM line {line_number} has invalid time values"
            ) from error
        turns.append(SpeakerTurn(start, start + duration, fields[7]))
    if uri is None and len(uris) > 1:
        raise ValueError(
            "RTTM file contains multiple recording IDs; select one with --uri"
        )
    if channel is None and len(channels) > 1:
        raise ValueError(
            "RTTM recording contains multiple channels; select one with --channel"
        )
    if not turns:
        raise ValueError(
            "RTTM file contains no SPEAKER turns for the selected recording"
        )
    return _turns(turns, "reference")


def read_uem(
    path: str | Path, *, uri: str | None = None, channel: str | None = None
) -> list[tuple[float, float]]:
    """Read four-field UEM regions: recording ID, channel, start, end."""
    regions = []
    uris = set()
    channels = set()
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 4:
            raise ValueError(f"UEM line {line_number} must have four fields")
        recording_id = fields[0]
        uris.add(recording_id)
        if uri is not None and recording_id != uri:
            continue
        uem_channel = fields[1]
        channels.add(uem_channel)
        if channel is not None and uem_channel not in {"*", channel}:
            continue
        try:
            start, end = float(fields[2]), float(fields[3])
        except ValueError as error:
            raise ValueError(
                f"UEM line {line_number} has invalid time values"
            ) from error
        regions.append((start, end))
    if uri is None and len(uris) > 1:
        raise ValueError(
            "UEM file contains multiple recording IDs; select one with --uri"
        )
    specific_channels = channels - {"*"}
    if channel is None and len(specific_channels) > 1:
        raise ValueError(
            "UEM recording contains multiple channels; select one with --channel"
        )
    if not regions:
        raise ValueError("UEM file contains no regions for the selected recording")
    return _regions(regions)


def read_pipeline_csv(path: str | Path) -> list[SpeakerTurn]:
    """Read the Start_Seconds, End_Seconds, and Speaker_ID output columns."""
    turns = []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"Start_Seconds", "End_Seconds", "Speaker_ID"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "CSV needs Start_Seconds, End_Seconds, and Speaker_ID columns"
            )
        for line_number, row in enumerate(reader, 2):
            try:
                start = float(row["Start_Seconds"])
                end = float(row["End_Seconds"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"CSV line {line_number} has invalid time values"
                ) from error
            speaker = (row["Speaker_ID"] or "").strip()
            cluster = (row.get("Cluster") or "").strip()
            if speaker.casefold() in {"", "unknown"} and cluster.casefold() not in {
                "",
                "nan",
                "none",
            }:
                speaker = f"cluster:{cluster}"
            assignable = speaker.casefold() not in {"", "unknown"}
            if not assignable:
                speaker = f"unassigned-row:{line_number}"
            turns.append(SpeakerTurn(start, end, speaker, assignable))
    return _turns(turns, "hypothesis")
