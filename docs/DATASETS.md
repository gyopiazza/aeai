# Datasets

The model is trained on commands and the tool calls that carry them out. Caption corpora, mixing essays, and audio-only sets are out of scope: this checkpoint does not take audio, and it is not trained to talk about music.

## What is in the splits

| Source | Rows (train) | Why it is here |
| --- | --- | --- |
| `legacy` | 1356 | The episodes already generated in this project. A teacher model chose plugin values against a mock device, and wrote note lists for short musical commands. Those decisions are kept. The original tool names are thrown away and assigned again at render time. |
| `synth_plugin` | 3558 | Original programs for a synth, EQ, compressor, reverb, delay, saturator, and limiter. Each command has a determined parameter target, including the normalized value implied by the control's curve. Some turns are a search or an inspect, then a write. Some turns refuse because the control is not on the device. |
| `synth_music` | 2562 | Original drum patterns, basslines, chord progressions, clip edits (quantize, transpose, humanize, velocity), and a few two-bar stacks. The label is an abstract note list or an edit operation, not a MIDI file. |
| `synth_mix` | 1746 | Fader, pan, mute, solo, sends, device insert, tempo, meter, and filter automation. Some turns have to list tracks before they know which number the vocal is. |
| `groove` | 1200 | Human drum performances from the Groove MIDI Dataset, clipped to two bars. The prompt lists role, beat, duration, and velocity. The model has to write that performance through the session's note encoding. |

Val and holdout use the same sources. Holdout sessions use a disjoint set of tool names and argument keys. `python -m aeai.eval_holdout` checks that.

Counts move if you change `configs/prepare.toml` and run `python -m aeai.data.prepare`.

## Groove MIDI

[Groove MIDI](https://magenta.tensorflow.org/datasets/groove) (Google Magenta) is CC BY 4.0. The prepare step downloads the MIDI-only zip (3.1 MB, sha256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`) into `data/cache/`, which is not committed. Credit the Groove MIDI Dataset if you redistribute the converted rows. The official test split is placed in our holdout so those performances are not also in train.

## Considered and left out

These are the sets people usually reach for. They are the wrong object for this model, or they cannot be shipped in a training repo.

- **Lakh MIDI, MetaMIDI, GigaMIDI.** Large symbolic corpora. The compositions are copyrighted, and the archives are tens to hundreds of gigabytes. A command-to-action model does not need a pile of unlicensed songs.
- **MAESTRO, GiantMIDI-Piano.** Aligned piano audio and MIDI. Licenses are non-commercial or research-only, and this model has no audio input.
- **POP909.** Useful melody / bridge / piano splits, distributed for research only.
- **Slakh2100.** Multitrack audio rendered from Lakh. Same copyright problem, plus about 145 GB of audio this model cannot hear.
- **MusicCaps, MusicBench, MagnaTagATune.** Captions and tags. That is prose about sound, which this project does not train.
- **MUSDB18, MedleyDB.** Stem audio for separation and remixing. Same limit: no audio encoder.
- **Serum, Vital, and DX7 factory banks.** Preset copyright is unclear, and an unlabeled preset dump does not pair a command with an action.
- **Surge XT factory presets.** The synth is GPL. Shipping the banks as training text is a murkier right than writing our own parameter programs, which already name the target in the command.

The synthetic programs are the main set because each command has one checkable action. Groove adds real velocities and microtiming. The legacy file adds plugin decisions that were checked against a live parameter list.
