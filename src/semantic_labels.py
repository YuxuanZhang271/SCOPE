"""Canonical Gastro28 semantic IDs used by the SCOPE student."""

import json
from pathlib import Path

BACKGROUND_ID = 0

# Raw polygon IDs 1–27 match the CRF surgical-category ordering. The old
# per-case data_config.yaml files have stale and inconsistent `nc` fields.
SEMANTIC_NAMES = (
    "Background",
    "Common hepatic artery",
    "Proper hepatic artery",
    "Gastroduodenal artery",
    "Left gastric artery",
    "Right gastric artery",
    "Left gastric vein",
    "Right gastric vein",
    "Pancreas",
    "Duodenal stump",
    "Liver",
    "Gallbladder",
    "Curved grasper",
    "Straight grasper",
    "Irrigation tube",
    "Harmonic scalpel",
    "Stapler",
    "Hem-o-lok",
    "Gauze",
    "Endoscopic scissor",
    "Needle holder",
    "Needle",
    "Suture",
    "Falciform ligament",
    "Stomach",
    "Hemoloc applier",
    "Blood pool",
    "Ligasure",
)

NUM_SEMANTIC_CLASSES = len(SEMANTIC_NAMES)
RAW_ID_TO_TRAIN_ID = {class_id: class_id for class_id in range(NUM_SEMANTIC_CLASSES)}
SEMANTIC_ID_TO_NAME = dict(enumerate(SEMANTIC_NAMES))

SEMANTIC_NAME_ALIASES = {
    "BG": "Background",
    "Nndoscopic scissor": "Endoscopic scissor",
}

SEMANTIC_MAP_VERSION = "gastro28_crf_catalog_v1"


def semantic_map_manifest() -> dict:
    """Return a JSON-serializable, stable representation of the class map."""

    return {
        "format": SEMANTIC_MAP_VERSION,
        "mapping_source": (
            "CRF surgical catalog, checked against Gastro28 context metadata "
            "and observed raw polygon IDs"
        ),
        "num_classes": NUM_SEMANTIC_CLASSES,
        "background_id": BACKGROUND_ID,
        "raw_id_to_train_id": {
            str(raw_id): train_id
            for raw_id, train_id in RAW_ID_TO_TRAIN_ID.items()
        },
        "classes": [
            {"id": class_id, "name": name}
            for class_id, name in enumerate(SEMANTIC_NAMES)
        ],
        "name_aliases": dict(SEMANTIC_NAME_ALIASES),
    }


def write_or_validate_semantic_manifest(dataset_root: Path) -> Path:
    """Keep the canonical map beside the generated per-case supervision."""

    path = Path(dataset_root) / "semantic_classes.json"
    expected = semantic_map_manifest()
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current != expected:
            raise ValueError(
                f"Existing semantic map does not match {SEMANTIC_MAP_VERSION}: {path}"
            )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path
