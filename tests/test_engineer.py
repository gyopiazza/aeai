"""Engineering episodes: curve-backed numbers, no network."""

from __future__ import annotations

import random
import re
import unittest

from aeai.dsp import DSP_ARCHETYPES, norm_to_physical, physical_to_norm
from aeai.engineer import check_engineer_episode, engineer_episodes


def _change(episode, concept):
    control = next(item for item in episode["checks"]["controls"] if item["concept"] == concept)
    for turn in episode["turns"]:
        for action in turn.get("actions") or []:
            if action["capability"] != "plugin.params.set":
                continue
            if int(action["args"]["device"]) != int(control["device"]):
                continue
            for change in action["args"]["changes"]:
                if change["name"] == control["param"]:
                    return change, DSP_ARCHETYPES[control["archetype"]][concept]
    raise AssertionError(concept)


def _points(episode):
    control = episode["checks"]["controls"][0]
    action = next(
        item
        for turn in episode["turns"]
        for item in turn["actions"]
        if item["capability"] == "plugin.automation.write"
    )
    spec = DSP_ARCHETYPES[control["archetype"]][control["concept"]]
    return action["args"]["points"], spec


class EngineerTest(unittest.TestCase):
    def test_batch_passes_checker(self):
        episodes = engineer_episodes(random.Random(0), 12)
        self.assertEqual(len(episodes), 12)
        self.assertEqual(len({episode["id"] for episode in episodes}), 12)
        for episode in episodes:
            self.assertTrue(episode["id"].startswith("eng-"))
            self.assertEqual(episode["source"], "engineer")
            check_engineer_episode(episode)
        self.assertTrue(any(episode["checks"]["kind"] == "delay" for episode in episodes))
        self.assertTrue(any("AOSP" in episode["request"] for episode in episodes))

    def test_deterministic(self):
        self.assertEqual(
            engineer_episodes(random.Random(2), 8),
            engineer_episodes(random.Random(2), 8),
        )

    def test_dotted_eighth(self):
        episodes = engineer_episodes(random.Random(0), 12)
        delay = next(episode for episode in episodes if episode["checks"]["kind"] == "delay")
        change, spec = _change(delay, "delay_time")
        target = 0.75 * 60000 / delay["tempo"]
        decoded = norm_to_physical(change["norm"], spec)
        self.assertLess(abs(decoded - target) / target, 0.02)

    def test_cut_moves_gain_down(self):
        episodes = engineer_episodes(random.Random(0), 12)
        cut = next(
            episode
            for episode in episodes
            if episode["checks"]["kind"] == "relative" and re.search(r"\bcut\b", episode["request"], re.I)
        )
        change, spec = _change(cut, "low_mid_gain")
        self.assertEqual(spec["unit"], "dB")
        observed = next(
            turn["observations"][0]["params"][change["name"]]["value"]
            for turn in cut["turns"]
            if turn["observations"] and turn["observations"][0].get("type") == "params"
        )
        self.assertLess(change["phys"], norm_to_physical(observed, spec))

    def test_ramp_norm_matches_curve(self):
        episodes = engineer_episodes(random.Random(0), 12)
        ramp = next(episode for episode in episodes if episode["checks"]["kind"] == "ramp")
        points, spec = _points(ramp)
        self.assertEqual([point["beat"] for point in points], [0, 32])
        for point in points:
            self.assertAlmostEqual(point["norm"], round(physical_to_norm(point["phys"], spec), 4), places=4)


if __name__ == "__main__":
    unittest.main()
