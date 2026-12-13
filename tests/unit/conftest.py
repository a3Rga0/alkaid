"""Shared helpers for the unit test suite."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

import pytest


@pytest.fixture
def make_junction() -> Callable[[Path, Path], None]:
    """Create a directory junction; skip the test when the platform cannot.

    Junctions are NTFS reparse points: machines whose temp directory sits on
    a non-NTFS volume cannot create them, and that is an environment limit,
    not a failure of the code under test.
    """

    def _make(link: Path, target: Path) -> None:
        try:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as e:
            pytest.skip(f"directory junctions unavailable here ({e})")

    return _make