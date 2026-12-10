"""Dataset-level case exclusions shared by training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence


EXCLUSION_MANIFEST_NAME = "case_exclusions.json"
EXCLUSION_MANIFEST_FORMAT = "scope_case_exclusions_v1"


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
) -> None:
    """Reject selections containing cases listed in the exclusion manifest."""

    excluded = load_excluded_cases(dataset_root)
    blocked = [(case, excluded[case]) for case in cases if case in excluded]
    if not blocked:
        return

    details = "; ".join(f"{case}: {reason}" for case, reason in blocked)
    manifest_path = Path(dataset_root) / EXCLUSION_MANIFEST_NAME
    raise ValueError(
        f"{operation} includes excluded case(s): {details}. "
        f"See {manifest_path}."
    )
