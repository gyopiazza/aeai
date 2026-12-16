"""Checks for the offline DAW episode generator."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from aeai.daw_episodes import load_daw_episodes
from aeai.dsp import DSP_ARCHETYPES, physical_to_norm

ROOT = Path(__file__).resolve().parents[1]


def _actions(episode):
    for turn in episode["turns"]:
        for action in turn["actions"]:
            yield action


class DawGeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes, cls.skipped = load_daw_episodes(ROOT / "data" / "raw" / "daw")

    def test_load_counts(self):
        self.assertGreater(len(self.episodes), 200)
        self.assertLess(self.skipped, 5)

    def test_note_kinds(self):
        kinds = {episode["note_kind"] for episode in self.episodes}
        self.assertIn("drum", kinds)
        self.assertIn("tonal", kinds)

    def test_edit_and_merge(self):
        edits = merges = False
        for episode in self.episodes:
            for action in _actions(episode):
                if action["capability"] == "clip.notes.edit":
                    edits = True
                if action["capability"] == "clip.notes.write" and action["args"].get("mode") == "merge":
                    merges = True
        self.assertTrue(edits)
        self.assertTrue(merges)

    def test_partial_missing_control(self):
        found = False
        for episode in self.episodes:
            sets = any(action["capability"] == "plugin.params.set" for action in _actions(episode))
            missing = any(
                turn.get("code") == "missing_control" and (turn.get("text") or "").strip() and not turn.get("actions")
                for turn in episode["turns"]
            )
            found = found or (sets and missing)
        self.assertTrue(found)

    def test_compressor_threshold_curve(self):
        spec = DSP_ARCHETYPES["compressor"]["threshold"]
        found = False
        for episode in self.episodes:
            match = re.search(r"compressor threshold(?: down)? to (-?\d+(?:\.\d+)?) dB", episode["request"])
            if not match:
                continue
            stated = float(match.group(1))
            for action in _actions(episode):
                if action["capability"] != "plugin.params.set":
                    continue
                for change in action["args"]["changes"]:
                    if change.get("unit") != "dB" or abs(float(change["phys"]) - stated) > 0.01:
                        continue
                    self.assertEqual(
                        round(physical_to_norm(stated, spec), 4),
                        round(float(change["norm"]), 4),
                    )
                    found = True
        self.assertTrue(found)


if __name__ == "__main__":
    unittest.main()
