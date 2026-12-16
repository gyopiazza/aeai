"""Round-trips, disjoint surfaces, DAW episode conversion, and a tiny prepare."""

from __future__ import annotations

import json
import random
import unittest
from pathlib import Path

from aeai.binding import (
    HOLDOUT_KEYS,
    TRAIN_KEYS,
    Binding,
    decode_calls,
    encode_actions,
    same_actions,
    sample_binding,
)
from aeai.canonical import CAPABILITIES, canonical_mcp_document, write_canonical_schema
from aeai.data.prepare import build_rows, collect_episodes, write_splits
from aeai.dsp import change_for, physical_to_norm, build_device
from aeai.eval_holdout import check
from aeai.daw_episodes import load_daw_episodes
from aeai.midi_read import parse_smf
from aeai.model_gate import assert_small_enough, estimate_transformer_params
from aeai.wire import parse_json_calls, parse_xml_calls, render_output

ROOT = Path(__file__).resolve().parents[1]


def _note(pitch, start, duration=0.5, velocity=100, role=None):
    item = {"pitch": pitch, "start": start, "duration": duration, "velocity": velocity}
    if role:
        item["role"] = role
    return item


def _sample_actions(note_kind: str):
    actions = [
        {"capability": "transport.set_tempo", "args": {"bpm": 124}},
        {"capability": "transport.set_meter", "args": {"numerator": 4, "denominator": 4}},
        {"capability": "track.gain", "args": {"track": 3, "db": -2.5}},
        {"capability": "track.pan", "args": {"track": 3, "pan": -0.25}},
        {"capability": "track.mute", "args": {"track": 2, "mute": True}},
        {"capability": "track.send", "args": {"track": 3, "bus": 1, "amount": 0.2}},
        {"capability": "plugin.insert", "args": {"track": 3, "role": "compressor", "position": 1}},
        {"capability": "plugin.bypass", "args": {"track": 3, "device": 1, "bypass": False}},
        {
            "capability": "plugin.params.set",
            "args": {
                "track": 3,
                "device": 1,
                "changes": [
                    {"name": "Cutoff", "norm": 0.42, "phys": 842.5, "unit": "Hz"},
                    {"name": "Mode", "norm": 0.7, "phys": "Saw", "unit": "enum"},
                ],
            },
        },
        {
            "capability": "clip.notes.edit",
            "args": {"track": 1, "slot": 0, "op": "transpose", "amount": 3},
        },
        {
            "capability": "clip.notes.edit",
            "args": {"track": 1, "slot": 0, "op": "quantize", "amount": "1/16"},
        },
        {"capability": "session.report", "args": {"code": "missing_control", "detail": "No sidechain."}},
    ]
    if note_kind == "drum":
        actions.append(
            {
                "capability": "clip.notes.write",
                "args": {
                    "track": 1,
                    "slot": 0,
                    "mode": "replace",
                    "notes": [
                        _note(36, 0, role="kick"),
                        _note(38, 1, role="snare"),
                        _note(42, 1.5, 0.25, 80, "closed_hat"),
                    ],
                },
            }
        )
    else:
        actions.append(
            {
                "capability": "clip.notes.write",
                "args": {
                    "track": 1,
                    "slot": 0,
                    "mode": "merge",
                    "notes": [_note(69, 0, 3.5, 88), _note(72, 0, 3.5, 88), _note(76, 0, 3.5, 80)],
                },
            }
        )
    return actions


class PipelineTest(unittest.TestCase):
    def test_curves_round_trip(self):
        rng = random.Random(1)
        params = build_device(rng, "parametric_eq", omit_prob=0)
        change = change_for(params, "low_mid_gain", -3)
        self.assertIsNotNone(change)
        spec = params[change["name"]]["spec"]
        self.assertAlmostEqual(physical_to_norm(-3, spec), change["norm"], places=3)

    def test_alias_pools_are_disjoint(self):
        train = {name for options in TRAIN_KEYS.values() for name in options}
        holdout = {name for options in HOLDOUT_KEYS.values() for name in options}
        self.assertFalse(train & holdout)

    def test_action_round_trip_across_shapes(self):
        for pool in ("train", "holdout"):
            for note_kind in ("tonal", "drum", "none"):
                for index in range(8):
                    rng = random.Random(f"{pool}-{note_kind}-{index}")
                    binding = sample_binding(
                        rng,
                        pool=pool,
                        note_kind=note_kind if note_kind != "none" else "none",
                        allow_phys=True,
                        preserve_time=False,
                        canonical=(pool == "train" and index == 0),
                        meter=(4, 4),
                    )
                    actions = [
                        action
                        for action in _sample_actions("drum" if note_kind == "drum" else "tonal")
                        if not (note_kind == "none" and action["capability"] == "clip.notes.write")
                    ]
                    if note_kind == "none":
                        actions = [action for action in actions if action["capability"] != "clip.notes.write"]
                    calls = encode_actions(binding, actions)
                    for tool_format, parser in (
                        ("minicpm5_xml", parse_xml_calls),
                        ("json_calls", parse_json_calls),
                    ):
                        parsed = parser(render_output(calls, "", tool_format))
                        decoded = decode_calls(binding, parsed)
                        self.assertTrue(
                            same_actions(binding, actions, decoded),
                            f"{pool} {binding.shape} {note_kind} {tool_format} {binding.pitch_codec}",
                        )

    def test_velocity_unit_round_trip(self):
        rng = random.Random(4)
        binding = sample_binding(
            rng, pool="train", note_kind="tonal", allow_phys=False, preserve_time=True, meter=(4, 4)
        )
        binding.vel_codec = "unit"
        binding.pitch_codec = "midi"
        binding.time_codec = "beats"
        binding.remap_drums = False
        binding.shape = "batched"
        for velocity in range(1, 128):
            actions = [
                {
                    "capability": "clip.notes.write",
                    "args": {
                        "track": 1,
                        "slot": 0,
                        "mode": "replace",
                        "notes": [_note(60, 0, 1, velocity)],
                    },
                }
            ]
            decoded = decode_calls(binding, encode_actions(binding, actions))
            self.assertEqual(decoded[0]["args"]["notes"][0]["velocity"], velocity)

    def test_daw_episodes_load(self):
        episodes, skipped = load_daw_episodes(ROOT / "data" / "raw" / "daw")
        self.assertGreater(len(episodes), 200)
        self.assertLess(skipped, 5)
        kinds = {episode["note_kind"] for episode in episodes}
        self.assertIn("tonal", kinds)
        self.assertTrue(any(turn["text"] for episode in episodes for turn in episode["turns"]))

    def test_midi_reader(self):
        # One note, middle C, quarter note, velocity 100, 480 ppq.
        track = bytearray()

        def vlq(value: int) -> bytes:
            out = [value & 0x7F]
            value >>= 7
            while value:
                out.append((value & 0x7F) | 0x80)
                value >>= 7
            return bytes(reversed(out))

        track += vlq(0) + bytes([0x90, 60, 100])
        track += vlq(480) + bytes([0x80, 60, 0])
        track += vlq(0) + bytes([0xFF, 0x2F, 0x00])
        header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + (480).to_bytes(2, "big")
        chunk = b"MTrk" + len(track).to_bytes(4, "big") + bytes(track)
        _, notes = parse_smf(header + chunk)
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["pitch"], 60)
        self.assertEqual(notes[0]["velocity"], 100)
        self.assertAlmostEqual(notes[0]["start"], 0)
        self.assertAlmostEqual(notes[0]["duration"], 1)

    def test_size_gate(self):
        small = {
            "hidden_size": 1536,
            "num_hidden_layers": 24,
            "vocab_size": 128000,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "tie_word_embeddings": True,
        }
        self.assertLess(estimate_transformer_params(small), 2_000_000_000)
        assert_small_enough(small)
        huge = dict(small, num_hidden_layers=80, hidden_size=4096, intermediate_size=14336, vocab_size=128000)
        with self.assertRaises(SystemExit):
            assert_small_enough(huge)

    def test_prepare_smoke_and_holdout(self):
        config = {
            "seed": 3,
            "bindings_per_episode": 2,
            "holdout_bindings": 2,
            "canonical_fraction": 0.5,
            "holdout_fraction": 0.2,
            "val_fraction": 0.2,
            "daw": True,
            "plugin_episodes": 12,
            "music_episodes": 12,
            "mix_episodes": 12,
            "groove": False,
            "groove_train": 0,
            "groove_validation": 0,
            "groove_test": 0,
            "max_per_source": 8,
        }
        episodes, _notes = collect_episodes(config, ROOT)
        self.assertGreaterEqual(len(episodes), 12)
        rows = build_rows(episodes, config)
        out = ROOT / "data" / "cache" / "smoke"
        write_splits(rows, out, ["smoke"], config)
        for split in ("train", "val", "holdout"):
            self.assertTrue((out / f"{split}.jsonl").exists())
            self.assertGreater(sum(1 for _ in (out / f"{split}.jsonl").open()), 0)
        report = check(out)
        self.assertEqual(report["failures"], [], json.dumps(report["failures"], indent=2))
        # Reference names are one binding, not the only one.
        names = set()
        canonical_rows = 0
        for line in (out / "train.jsonl").open():
            row = json.loads(line)
            for tool in row["tools"]:
                names.add(tool["function"]["name"])
            if row["binding"].get("canonical"):
                canonical_rows += 1
        self.assertGreater(len(names), 10)
        self.assertGreater(canonical_rows, 0)
        self.assertLess(canonical_rows, sum(1 for _ in (out / "train.jsonl").open()))

    def test_canonical_schema_file(self):
        path = write_canonical_schema()
        self.assertEqual(json.loads(path.read_text()), canonical_mcp_document())
        names = [tool["name"] for tool in json.loads(path.read_text())["result"]["tools"]]
        self.assertEqual(len(names), len(CAPABILITIES))
        self.assertIn("clip_notes_write", names)
        self.assertIn("plugin_params_set", names)


if __name__ == "__main__":
    unittest.main()
