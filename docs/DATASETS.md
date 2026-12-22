# Datasets

The model is trained on commands and the tool calls that carry them out. Caption corpora, mixing essays, and audio-only sets are out of scope: this checkpoint does not take audio, and it is not trained to talk about music.

## What is in the splits

| Source | Rows (train) | Why it is here |
| --- | --- | --- |
| `synth_plugin` | 4194 | Plugin writes against devices whose parameter lists differ. One slice is a short Helm patch (the command names the patch and the controls, and the values are the ones in that file). Another is the original subtractive, EQ, and dynamics recipes. The rest are FM (DX7 parameter names), wavetable and granular (Surge names), and sampler (SFZ opcodes). If the request names a control the device did not return, the model sets the controls that exist and reports only the missing ones. |
| `synth_bank` | 10599 | Real patches, one section at a time so a row stays inside the training length. 822 Helm sections, 1354 Surge XT sections, and 607 Serum sections (167 Serum 1 presets and 53 Serum 2 presets). The command names the synth, the patch, and the controls. The numbers are only in the action. |
| `repertoire` | 2055 | Public-domain Bach chorales (Boulanger-Lewandowski pitch sequences, [czhuang/JSB-Chorales-dataset](https://github.com/czhuang/JSB-Chorales-dataset)). The prompt states the key and the length. The notes are the phrase. Some rows are the bass under named chords, a `clip.notes.edit`, or a merge that doubles the soprano. A phrase is kept only when every pitch fits the key in the prompt. |
| `daw` | 2046 | `data/raw/daw/daw_mcp_train.jsonl`, regenerated offline. Numbers come from `physical_to_norm`. Edits are `clip.notes.edit`, added notes use `merge`, drums keep their roles, and a missing control is reported only when that device does not have it. |
| `engineer` | 1890 | Relative moves from the current value, a dotted-eighth delay computed from the tempo, an EQ-then-compressor insert plus a send, and several automation shapes. The published numbers are the Android Open Source Project equalizer and preset-reverb tables (Apache-2.0), in `data/raw/effects/`. |
| `compose` | 12102 | Mix-and-match rows for the synthetic synth, equalizer, compressor, limiter, delay, reverb, and saturator. Each word owns its own controls and a range (`pluck` owns the amp envelope, `bass` owns octave and cutoff, and the same split covers the other devices). The prompt names the words. The numbers are only in the action. Some full combinations, including pluck bass warm, are forced into holdout, so that exact mix is never in train. `configs/prepare.toml` sets `compose_episodes` to 2400 train-pool episodes plus one held-out episode per wording. Each episode is an inspect followed by a write, so the row count is about twice the episode count. |
| `synth_mix` | 1746 | Fader, pan, mute, solo, sends, device insert, tempo, meter, and one filter automation. Some turns have to list tracks before they know which number the vocal is. |
| `groove` | 1200 | Human drum performances from the Groove MIDI Dataset, clipped to two bars. The prompt is style, tempo, meter, and which roles occur. The performance itself is only the label. |

Val and holdout use the same sources. Holdout sessions use a disjoint set of tool names and argument keys. `python -m aeai.eval_holdout` checks that.

Counts move if you change `configs/prepare.toml` and run `python -m aeai.data.prepare`.

## Sources and licenses

[Groove MIDI](https://magenta.tensorflow.org/datasets/groove) (Google Magenta) is CC BY 4.0. The prepare step downloads the MIDI-only zip (3.1 MB, sha256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`) into `data/cache/`, which is not committed. Credit the Groove MIDI Dataset if you redistribute the converted rows. The official test split is placed in our holdout so those performances are not also in train.

Helm factory presets under `data/raw/helm/` come from [mtytel/helm](https://github.com/mtytel/helm), commit `abdedd52`. 269 patches are CC BY 4.0. Five Cris Owl Alvarez bass patches in that same bank are GPL-3.0-or-later. Authors are listed in `data/raw/helm/CREDITS.txt`. A `synth_bank` episode sets one section of the file (oscillators, filter, or amp and effects), not a handwritten recipe.

Surge XT factory patches are extracted into `data/raw/surge/patches.jsonl` from [surge-synthesizer/surge](https://github.com/surge-synthesizer/surge) `resources/data/patches_factory` at commit `93d4e2b1`. That bank is GPL-3.0-or-later. The license text is `data/raw/surge/LICENSE`. `patches_3rdparty` is not included, and neither is the wavetable audio. An episode sets scene A oscillators or scene A's filter and amp envelope. Scene B is included only when the patch is split or layered. Display values follow Surge's own curves (cutoff is `440 * 2^(semitones/12)`, envelope time is `2^raw` seconds, level is `18 * log2(amplitude)` dB). These files are not covered by the MIT license at the repository root.

Serum patches under `data/raw/serum/` are parameter extracts of a local Azpex folder: 167 Serum 1 `.fxp` files and 53 Serum 2 `.SerumPreset` files. Serum 1 menus in that folder are Serum Bank Vol 1, Ultraviolet, Serum Bank V2, and Serum Bank IV. Authors are listed in `data/raw/serum/CREDITS.txt`. A Serum 1 episode sets oscillators, the filter and amp envelope, or the effect rack. A Serum 2 episode sets oscillators or the filter and amp envelope. Cutoff is `8 * (22050/8)^n` Hz and envelope time is `32 * n^5` seconds. Wavetable audio is not included, including the loose files in that folder's `sounds/` directory. These presets are commercial and are not covered by the MIT license at the repository root.

The chorale pickle is downloaded into `data/cache/jsb-chorales-16th.pkl` on the first prepare. The compositions are public domain. The 16th-note encoding is the Boulanger-Lewandowski split redistributed by czhuang/JSB-Chorales-dataset. Velocity is not in the file; every note is written at velocity 80.

`data/raw/effects/aosp_presets.json` is the Android equalizer and preset-reverb parameter table, Apache-2.0. See `data/raw/effects/CREDITS.txt`. Soft-preset gains are the published dB values. The header stores Q times 100, so 96 is used as Q 0.96.

## Considered and left out

These are the sets people usually reach for. They are the wrong object for this model, or they cannot be shipped in a training repo.

- **Lakh MIDI, MetaMIDI, GigaMIDI.** Large symbolic corpora. The compositions are copyrighted, and the archives are tens to hundreds of gigabytes. A command-to-action model does not need a pile of unlicensed songs.
- **MAESTRO, GiantMIDI-Piano.** Aligned piano audio and MIDI. Licenses are non-commercial or research-only, and this model has no audio input.
- **POP909.** Useful melody / bridge / piano splits, distributed for research only.
- **Slakh2100.** Multitrack audio rendered from Lakh. Same copyright problem, plus about 145 GB of audio this model cannot hear.
- **MusicCaps, MusicBench, MagnaTagATune.** Captions and tags. That is prose about sound, which this project does not train.
- **MUSDB18, MedleyDB.** Stem audio for separation and remixing. Same limit: no audio encoder.
- **Vital factory presets.** The synth source is GPL-3.0. The presets that ship with Vital are under a separate license. The Vital README says not to distribute them. Relicensing this project does not change that.
- **Yamaha DX7 ROM cartridges.** Those voice dumps are Yamaha's copyright. A GPL license on this repository does not license them, and a third party putting a CC0 badge on a collection of other people's cartridges does not either. The FM episodes still use the published DX7 parameter names.

The inverse-fx Hugging Face set was inspected and skipped: its card is licensed as MUSDB18, and the rows name copyrighted recordings.

The template music generator (`music_episodes` in `src/aeai/synth.py`) is still in the tree. `configs/prepare.toml` sets `music_episodes` to 0 so those four drum grids and four chord loops are not in the splits. The chorales and Groove are the composition set.
