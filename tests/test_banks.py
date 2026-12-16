"""Helm patch parsing and fault-tolerant plugin episodes. No network."""

from __future__ import annotations

import json
import random
import unittest
from pathlib import Path

from aeai.banks import changes_for, patches, section_changes, SECTIONS
from aeai.serum_bank import decode as serum_decode
from aeai.serum_bank import patches as serum_patches
from aeai.serum_bank import sections as serum_sections
from aeai.surge_bank import decode, patches as surge_patches
from aeai.synth import bank_episodes, plugin_episodes

ROOT = Path(__file__).resolve().parents[1]
HELM = ROOT / "data" / "raw" / "helm"


def _sets(episode: dict) -> list[str]:
    names = []
    for turn in episode["turns"]:
        for action in turn["actions"]:
            if action["capability"] == "plugin.params.set":
                names.extend(change["name"] for change in action["args"]["changes"])
    return names


class BanksTest(unittest.TestCase):
    def test_helm_file_parses_to_a_known_key(self):
        path = HELM / "Bass" / "MT Filtered Bass 1.helm"
        settings = json.loads(path.read_text(encoding="utf-8"))["settings"]
        changes = changes_for(path)
        self.assertTrue(changes)
        for change in changes:
            self.assertIn(change["name"], settings)
            self.assertGreaterEqual(change["norm"], 0.0)
            self.assertLessEqual(change["norm"], 1.0)

    def test_committed_patches_are_cc_by_or_gpl(self):
        files = list(HELM.rglob("*.helm"))
        self.assertGreaterEqual(len(files), 270)
        gpl = 0
        for path in files:
            license_text = json.loads(path.read_text(encoding="utf-8"))["license"]
            self.assertNotIn("NonCommercial", license_text)
            self.assertNotIn("ShareAlike", license_text)
            self.assertNotIn("NoDerivatives", license_text)
            if "Creative Commons Attribution 4.0" in license_text:
                continue
            self.assertIn("GNU General Public License", license_text)
            self.assertIn("version 3", license_text)
            gpl += 1
        self.assertEqual(gpl, 5)

    def test_helm_sections_cover_filter_and_amp(self):
        patch = next(item for item in patches() if item["name"] == "MT Filtered Bass 1")
        titles = []
        for title, names in SECTIONS:
            changes = section_changes(patch["changes"], names)
            self.assertGreaterEqual(len(changes), 4)
            self.assertLessEqual(len(changes), 12)
            titles.append(title)
        self.assertEqual(titles, ["oscillators", "filter", "amp and effects"])

    def test_surge_factory_decodes_fm_bass(self):
        bank = surge_patches()
        self.assertGreaterEqual(len(bank), 600)
        patch = next(item for item in bank if item["file"] == "Basses/FM Bass 1.fxp")
        cutoff = decode("a_filter1_cutoff", patch["params"]["a_filter1_cutoff"], "hz")
        self.assertEqual(cutoff["phys"], 213.4285)
        self.assertEqual(cutoff["unit"], "Hz")
        osc = decode("a_osc1_type", patch["params"]["a_osc1_type"], "osc")
        self.assertEqual(osc["phys"], "Wavetable")
        attack = decode("a_env1_attack", patch["params"]["a_env1_attack"], "seconds")
        self.assertEqual(attack["phys"], 0.0039)
        self.assertEqual(attack["unit"], "s")

    def test_serum_curves_and_committed_banks(self):
        self.assertEqual(serum_decode("Fil Cutoff", 0.5)["phys"], 420)
        self.assertEqual(serum_decode("Fil Cutoff", 0.5)["unit"], "Hz")
        self.assertEqual(serum_decode("Env1 Atk", 0.5)["phys"], 1)
        self.assertEqual(serum_decode("Env1 Atk", 0.5)["unit"], "s")
        self.assertEqual(serum_decode("A Unison", 0.0)["phys"], 1)
        self.assertEqual(serum_decode("A Octave", 0.5)["phys"], 0)
        bank = serum_patches()
        self.assertGreaterEqual(sum(1 for item in bank if item["synth"] == "Serum"), 160)
        self.assertGreaterEqual(sum(1 for item in bank if item["synth"] == "Serum 2"), 50)
        patch = next(item for item in bank if item["file"] == "DRUMS/Drums - Hi Hat II.fxp")
        grouped = dict(serum_sections(patch))
        cutoff = next(change for change in grouped["filter and amp"] if change["name"] == "Fil Cutoff")
        self.assertEqual(cutoff, serum_decode("Fil Cutoff", patch["params"]["Fil Cutoff"]))
        self.assertNotEqual(cutoff["phys"], 420)
        for title in ("oscillators", "filter and amp", "effects"):
            self.assertGreaterEqual(len(grouped[title]), 4)
            self.assertLessEqual(len(grouped[title]), 12)
        serum2 = next(item for item in bank if item["synth"] == "Serum 2")
        self.assertGreaterEqual(len(serum_sections(serum2)), 2)

    def test_bank_episodes_hide_the_numbers(self):
        first = bank_episodes()
        second = bank_episodes()
        self.assertGreater(len(first), 800)
        self.assertEqual(first, second)
        surge = [episode for episode in first if 'Surge XT Basses patch "FM bass 1"' in episode["request"]]
        self.assertTrue(surge)
        for episode in surge:
            self.assertNotIn("213.4285", episode["request"])
            self.assertLessEqual(len(_sets(episode)), 12)
            self.assertGreaterEqual(len(_sets(episode)), 4)

    def test_plugin_episodes_count_and_seed(self):
        first = plugin_episodes(random.Random(0), 8)
        second = plugin_episodes(random.Random(0), 8)
        self.assertEqual(len(first), 8)
        self.assertEqual(first, second)

    def test_one_episode_sets_a_committed_helm_name(self):
        helm_names = {change["name"] for patch in patches() for change in patch["changes"]}
        episodes = plugin_episodes(random.Random(0), 8)
        self.assertTrue(any(set(_sets(episode)) & helm_names and "Helm" in episode["request"] for episode in episodes))

    def test_partial_reports_only_missing_controls(self):
        episodes = plugin_episodes(random.Random(0), 8)
        found = False
        for episode in episodes:
            set_names = []
            reported = False
            for turn in episode["turns"]:
                for action in turn["actions"]:
                    if action["capability"] == "plugin.params.set":
                        self.assertFalse(reported)
                        set_names.extend(change["name"] for change in action["args"]["changes"])
                if turn.get("code") == "missing_control":
                    reported = True
                    self.assertTrue(set_names)
                    self.assertEqual(turn["actions"], [])
                    for name in set_names:
                        self.assertNotIn(name, turn["text"])
            found = found or reported
        self.assertTrue(found)

    def test_owned_controls_are_not_reported_missing(self):
        episodes = plugin_episodes(random.Random(0), 8)
        owned = [
            episode
            for episode in episodes
            if episode["request"].startswith(("Set the wavetable controls", "Set the FM controls"))
        ]
        self.assertTrue(owned)
        for episode in owned:
            self.assertTrue(_sets(episode))
            self.assertFalse(any(turn.get("code") == "missing_control" for turn in episode["turns"]))
