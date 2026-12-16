"""Curves live in aeai.dsp. Kept so old imports do not grow a second copy."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from aeai.dsp import DSP_ARCHETYPES, build_device, change_for, norm_to_physical, physical_to_norm

__all__ = [
    "DSP_ARCHETYPES",
    "build_device",
    "change_for",
    "norm_to_physical",
    "physical_to_norm",
]
