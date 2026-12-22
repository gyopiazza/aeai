"""Compositional plugin episodes: words own ranges, held-out cells stay out."""

from __future__ import annotations

import random
import unittest

from aeai.compose import check_compose_episode, compose_episodes
from aeai.data.prepare import build_rows
from aeai.dsp import DSP_ARCHETYPES


def _change(episode, concept):
    control = None
    for factor in episode["checks"]["factors"]:
        for item in factor["controls"]:
            if item["concept"] == concept:
                control = item
    if control is None:
        raise AssertionError(concept)
    for turn in episode["turns"]:
        for action in turn.get("actions") or []:
            if action["capability"] != "plugin.params.set":
                continue
            for change in action["args"]["changes"]:
                if change["name"] == control["param"]:
                    return change
    raise AssertionError(concept)


class ComposeTest(unittest.TestCase):
    def test_batch_passes_checker(self):
        episodes = compose_episodes(random.Random(0), 40)
        self.assertGreater(len(episodes), 40)
        self.assertEqual(len({episode["id"] for episode in episodes}), len(episodes))
        archetypes = set()
        for episode in episodes:
            check_compose_episode(episode)
            archetypes.add(episode["checks"]["archetype"])
        self.assertEqual(
            archetypes,
            {
                "subtractive_synth",
                "parametric_eq",
                "compressor",
                "limiter",
                "delay",
                "reverb",
                "saturator",
            },
        )

    def test_deterministic(self):
        self.assertEqual(
            compose_episodes(random.Random(2), 12),
            compose_episodes(random.Random(2), 12),
        )

    def test_held_out_cell_is_absent_from_train_pool(self):
        episodes = compose_episodes(random.Random(1), 600)
        train = [episode for episode in episodes if episode["split_override"] is None]
        held = [episode for episode in episodes if episode["split_override"] == "holdout"]
        self.assertEqual(len(train), 600)
        banned = {tuple(episode["checks"]["words"]) for episode in held}
        for episode in train:
            self.assertNotIn(tuple(episode["checks"]["words"]), banned)
        plucks = [
            episode
            for episode in held
            if episode["checks"]["words"] == ["pluck", "bass", "warm"]
        ]
        self.assertGreaterEqual(len(plucks), 3)
        prompts = {episode["request"] for episode in plucks}
        self.assertTrue(any("pluck bass synth" in prompt for prompt in prompts))
        sample = plucks[0]
        sustain = _change(sample, "amp_sustain")
        cutoff = _change(sample, "cutoff")
        semi = _change(sample, "osc2_semi")
        resonance = _change(sample, "resonance")
        self.assertLessEqual(float(sustain["phys"]), 8)
        self.assertGreaterEqual(float(cutoff["phys"]), 110)
        self.assertLessEqual(float(cutoff["phys"]), 200)
        self.assertLessEqual(float(semi["phys"]), -7)
        self.assertGreaterEqual(float(semi["phys"]), -12)
        self.assertLessEqual(float(resonance["phys"]), 12)
        wave = _change(sample, "osc1_wave")
        self.assertIn(wave["phys"], ("Sine", "Triangle"))

    def test_each_held_out_word_still_appears_in_train(self):
        episodes = compose_episodes(random.Random(0), 600)
        train_words = {}
        held_words = {}
        for episode in episodes:
            archetype = episode["checks"]["archetype"]
            bucket = train_words if episode["split_override"] is None else held_words
            bucket.setdefault(archetype, set()).update(episode["checks"]["words"])
        for archetype, words in held_words.items():
            self.assertTrue(words <= train_words[archetype], archetype)

    def test_checker_rejects_a_value_outside_its_word(self):
        episode = next(
            item
            for item in compose_episodes(random.Random(0), 20)
            if item["checks"]["words"] == ["pluck", "bass", "warm"]
        )
        change = _change(episode, "amp_sustain")
        change["phys"] = 80
        spec = DSP_ARCHETYPES["subtractive_synth"]["amp_sustain"]
        from aeai.dsp import physical_to_norm

        change["norm"] = round(physical_to_norm(80, spec), 4)
        with self.assertRaises(AssertionError):
            check_compose_episode(episode)

    def test_rows_round_trip(self):
        episodes = compose_episodes(random.Random(4), 6)
        rows = build_rows(
            episodes,
            {
                "seed": 4,
                "bindings_per_episode": 2,
                "holdout_bindings": 1,
                "canonical_fraction": 0.0,
                "holdout_fraction": 0.1,
                "val_fraction": 0.05,
            },
        )
        self.assertTrue(any(row["source"] == "compose" for row in rows["train"]))
        self.assertTrue(all(row["source"] == "compose" for row in rows["holdout"]))
        from aeai.binding import Binding, decode_calls, same_actions

        for split in ("train", "holdout"):
            for row in rows[split]:
                binding = Binding.from_dict(row["binding"])
                decoded = decode_calls(binding, row["output"]["calls"])
                self.assertTrue(same_actions(binding, row["target"], decoded), row["id"])


if __name__ == "__main__":
    unittest.main()
