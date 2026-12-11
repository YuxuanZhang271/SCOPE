"""Dataset-level case exclusions shared by training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence


EXCLUSION_MANIFEST_NAME = "case_exclusions.json"
EXCLUSION_MANIFEST_FORMAT = "scope_case_exclusions_v1"
CASE_SPLIT_FORMAT = "scope_case_split_v1"


def load_case_split(manifest_path: Path) -> dict[str, list[str]]:
    """Load and validate a case-wise train/validation/test split manifest."""

    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Unable to read case split manifest {manifest_path}: {error}"
        ) from error

    if not isinstance(manifest, dict) or manifest.get("format") != CASE_SPLIT_FORMAT:
        raise ValueError(
            f"Unsupported case split manifest format in {manifest_path}."
        )

    split: dict[str, list[str]] = {}
    seen: set[str] = set()
    for group in ("train", "validation", "test"):
        cases = manifest.get(group)
        if (
            not isinstance(cases, list)
            or not cases
            or any(not isinstance(case, str) or not case.strip() for case in cases)
        ):
            raise ValueError(
                f"'{group}' must be a non-empty list of case IDs in {manifest_path}."
            )
        if len(cases) != len(set(cases)):
            raise ValueError(f"Duplicate case IDs in '{group}' of {manifest_path}.")
        overlap = seen.intersection(cases)
        if overlap:
            raise ValueError(
                f"Case leakage across split groups in {manifest_path}: "
                f"{sorted(overlap)}"
            )
        seen.update(cases)
        split[group] = list(cases)
    return split


def load_excluded_cases(dataset_root: Path) -> dict[str, str]:
    """Return excluded case IDs and reasons; absent manifests mean no exclusions."""

    manifest_path = Path(dataset_root) / EXCLUSION_MANIFEST_NAME
    if not manifest_path.is_file():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Unable to read case exclusion manifest {manifest_path}: {error}"
        ) from error

    if not isinstance(manifest, dict):
        raise ValueError(
            f"Case exclusion manifest must be a JSON object: {manifest_path}"
        )
    if manifest.get("format") != EXCLUSION_MANIFEST_FORMAT:
        raise ValueError(
            f"Unsupported case exclusion manifest format in {manifest_path}."
        )
    entries = manifest.get("excluded_cases")
    if not isinstance(entries, list):
        raise ValueError(
            f"'excluded_cases' must be a list in {manifest_path}."
        )

    excluded: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(
                f"Each excluded case must be an object in {manifest_path}."
            )
        case_name = entry.get("case")
        reason = entry.get("reason")
        if not isinstance(case_name, str) or not case_name.strip():
            raise ValueError(
                f"Excluded case entry has an invalid case ID in {manifest_path}."
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"Excluded case {case_name!r} has no reason in {manifest_path}."
            )
        if case_name in excluded:
            raise ValueError(
                f"Duplicate excluded case {case_name!r} in {manifest_path}."
            )
        excluded[case_name] = reason.strip()
    return excluded


def validate_case_selection(
    dataset_root: Path,
    cases: Sequence[str],
    *,
    operation: str = "dataset use",
    allow_partial_flow: bool = False,
) -> None:
    """Reject flow-incomplete cases unless task-wise partial use is enabled."""

    excluded = load_excluded_cases(dataset_root)
    if allow_partial_flow:
        return
    blocked = [(case, excluded[case]) for case in cases if case in excluded]
    if not blocked:
        return

    details = "; ".join(f"{case}: {reason}" for case, reason in blocked)
    manifest_path = Path(dataset_root) / EXCLUSION_MANIFEST_NAME
    raise ValueError(
        f"{operation} includes excluded case(s): {details}. "
        f"See {manifest_path}."
    )
