"""Hypothesis budgets used by the installed project's differential checks."""

import os
from pathlib import Path

from hypothesis import settings
from hypothesis.database import DirectoryBasedExampleDatabase

PROFILE = os.environ.get("RUM_PROFILE", "dev")
DIFFERENTIAL = settings(
    max_examples={"ci": 2000, "dev": 200, "nightly": 50000}[PROFILE],
    derandomize=PROFILE != "nightly",
    database=(
        DirectoryBasedExampleDatabase(
            Path(__file__).resolve().parents[1] / ".hypothesis"
        )
        if PROFILE == "nightly"
        else None
    ),
    deadline=None,
)
