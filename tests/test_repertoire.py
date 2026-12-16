"""Constraint checks for chorale episodes and drum prompts."""

from __future__ import annotations

import copy
import pickle
import re
import tempfile
import unittest
from pathlib import Path

from aeai.groove import groove_request
from aeai.repertoire import (
    check_episode,
    episodes_from_sequences,
    repertoire_episodes,
    sequences_from_json,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "chorale.json"
_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_MAJOR = (0, 2, 4, 5, 7, 9, 11)
_MINOR = (0, 2, 3, 5, 7, 8, 10)


def _episodes() -> list[dict]:
    return episodes_from_sequences(sequences_from_json(FIXTURE), 20)


class RepertoireTest(unittest.TestCase):
    def test_fixture_phrase_passes(self) -> None:
        sequences = sequences_from_json(FIXTURE)
        self.assertEqual(len(sequences), 2)
        episodes = episodes_from_sequences(sequences, 20)
        self.assertGreaterEqual(len(episodes), 4)
        for episode in episodes:
            check_episode(episode)
        harmony = next(episode for episode in episodes if episode["request"].startswith("Voice"))
        self.assertNotRegex(harmony["request"], r"\d+ \d+")
        self.assertNotIn("velocity", harmony["request"])
        self.assertIn("quarter-note homophony", harmony["request"])
        notes = harmony["turns"][0]["actions"][0]["args"]["notes"]
        self.assertTrue(all(note["duration"] == 1 for note in notes))

    def test_out_of_scale_pitch_fails(self) -> None:
        harmony = next(episode for episode in _episodes() if episode["request"].startswith("Voice"))
        match = re.search(r"in ([A-G]#?) (major|minor)", harmony["request"])
        if match is None:
            self.fail("key")
        root = _NAMES.index(match.group(1))
        steps = _MAJOR if match.group(2) == "major" else _MINOR
        allowed = {(root + step) % 12 for step in steps}
        broken = copy.deepcopy(harmony)
        notes = broken["turns"][0]["actions"][0]["args"]["notes"]
        used = {note["pitch"] for note in notes if note["start"] == notes[0]["start"]}
        foreign = next(pitch for pitch in range(48, 96) if pitch % 12 not in allowed and pitch not in used)
        notes[0]["pitch"] = foreign
        with self.assertRaises(AssertionError):
            check_episode(broken)

    def test_groove_request_omits_the_performance(self) -> None:
        request = groove_request("funk rock", 96.5, (4, 4), ["kick", "snare", "closed_hat", "kick"])
        self.assertNotIn("velocity", request)
        for line in request.splitlines():
            self.assertNotRegex(line, r"kick 0\.0000")
        self.assertIn("two bars", request)
        self.assertIn("96.5", request)
        self.assertIn("4/4", request)
        self.assertEqual(request.count("kick"), 1)

    def test_merge_notes_are_not_the_source_chord(self) -> None:
        merge = next(
            episode
            for episode in _episodes()
            if episode["turns"][0]["actions"][0]["args"].get("mode") == "merge"
        )
        action = merge["turns"][0]["actions"][0]["args"]["notes"]
        source = merge["source_notes"]
        self.assertNotEqual(action, source)
        source_chord = [note["pitch"] for note in source if note["start"] == 0]
        merge_chord = [note["pitch"] for note in action if note["start"] == 0]
        self.assertGreater(len(source_chord), 1)
        self.assertNotEqual(sorted(merge_chord), sorted(source_chord))
        self.assertEqual(merge_chord, [max(source_chord) + 12])
        for note in action:
            self.assertNotIn(str(note["pitch"]), merge["request"])

    def test_cached_pickle_note(self) -> None:
        sequences = sequences_from_json(FIXTURE)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with (cache / "jsb-chorales-16th.pkl").open("wb") as handle:
                pickle.dump({"train": sequences, "valid": [], "test": []}, handle)
            episodes, note = repertoire_episodes(cache, 2)
        self.assertEqual(note, "repertoire 2 (jsb cache hit)")
        self.assertEqual(len(episodes), 2)
        for episode in episodes:
            check_episode(episode)
