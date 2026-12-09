"""Canonical SCOPE surgical-phase IDs and names."""

TRANSITION_PHASE_ID = 0

SURGICAL_PHASE_NAMES = (
    "Duodenum transection",
    "Hepatic artery exposure",
    "Ligament incision",
    "Right gastric division",
    "Hepatic artery dissection",
    "Common hepatic dissection",
    "Coronary vein division",
)

PHASE_NAMES = ("Transition period", *SURGICAL_PHASE_NAMES)
NUM_PHASES = len(PHASE_NAMES)
