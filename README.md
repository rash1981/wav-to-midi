# wav-to-midi

Analyze the audio tracks in a playlist and generate configurable MIDI patterns
inspired by them. Pure Python standard library, no required dependencies.

## How it works

1. **Analyze** – for each track, estimates tempo, key/mode, a 16-step rhythm
   profile, onset density, dynamics, pitch-class distribution and a per-bar
   chord progression. Results are merged into one `profile.json`.
2. **Generate** – builds drums, bass, chords and melody. Chord movement
   (Markov chain), rhythm and melody pitch choices are weighted by the profile.
   A config file controls everything else.

## Requirements

- Python 3.8+
- Optional: `librosa` + `numpy` for more accurate analysis (see below).
- `ffmpeg` on your PATH, only for non-WAV input (mp3, flac, ogg, m4a, aac, opus).
  WAV files are read natively.

## How to use

### 1. Try the demo

```bash
python3 midigen.py demo -o demo.mid
```

Synthesizes two test loops, analyzes them and writes a MIDI file.

### 2. Analyze a playlist

`playlist` can be an `.m3u`/`.pls` file, a folder of audio files, or a single file.

```bash
python3 midigen.py analyze my_playlist.m3u -o profile.json
```

Use `--backend auto|librosa|builtin` (default `auto`: librosa if installed,
otherwise the built-in analyzer). The built-in analyzer reads the first 90
seconds of each track; librosa reads up to 180 seconds.

Only the first 90 seconds of each track are analyzed by the built-in backend. Tracks that fail to
decode are skipped with a message.

### 3. (Optional) Create a config

```bash
python3 midigen.py init-config -o config.json
```

Edit `config.json`; any key you remove falls back to its default.

### 4. Generate MIDI

```bash
python3 midigen.py generate profile.json -c config.json -o out.mid --seed 7
```

- `--seed N` makes output reproducible (the used seed is printed otherwise).
- `--bars N` overrides `bars` from the config.
- Without `-c`, defaults are used.

Open `out.mid` in any DAW or MIDI player. Tracks: Drums (channel 10), Bass,
Chords, Melody.

### Optional: librosa backend

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install librosa numpy soundfile
```

librosa adds beat tracking, CQT chroma on the harmonic component (better
key/chord estimates) and better onset detection.

## Configuration

| Key | Default | Description |
|---|---|---|
| `bars` | 16 | Length in bars (4/4) |
| `seed` | null | Random seed |
| `bpm` | null | Fixed tempo; null uses the analyzed tempo |
| `bpm_scale` | 1.0 | Multiplies analyzed tempo (e.g. 0.5 half-time) |
| `key` | null | Tonic such as `"A"`, `"F#"`; null uses analyzed key |
| `mode` | null | `major`, `minor`, `dorian`, `mixolydian`, `pentatonic_minor`, `pentatonic_major` |
| `swing` | 0.0 | 0–0.5, delays off-beat 16ths |
| `humanize` | 0.15 | 0–1 timing/velocity jitter |
| `influence` | 0.8 | 0–1, how strongly the playlist shapes rhythm, chords and pitches (0 = generic) |
| `density` | 1.0 | Multiplier on note density |
| `source_tracks` | null | List of track filenames to learn from; null uses all |
| `layers.<name>.enabled` | true | Toggle `drums`, `bass`, `chords`, `melody` |
| `layers.<name>.velocity` | varies | Base velocity |
| `layers.<name>.octave` / `program` | varies | Register and General MIDI instrument (not drums) |
| `layers.chords.voicing` | `triad` | `triad` or `seventh` |
| `layers.chords.style` | `sustain` | `sustain`, `arp` or `rhythm` |
| `layers.melody.range` | 12 | Melody range in semitones |
| `layers.melody.leap_probability` | 0.2 | Chance of ignoring stepwise motion |
| `layers.melody.rest_probability` | 0.2 | Chance of resting on a strong beat |

Example: a half-time, swung D dorian groove using only two tracks:

```json
{
  "key": "D",
  "mode": "dorian",
  "bpm_scale": 0.5,
  "swing": 0.3,
  "source_tracks": ["song_a.mp3", "song_b.mp3"],
  "layers": { "chords": { "style": "arp" }, "melody": { "enabled": false } }
}
```

## Limitations

- Assumes 4/4 time; tempo and key estimates are approximate (a key and its
  relative major/minor can be confused).
- The built-in analyzer uses a pure-Python FFT, so it takes a few seconds per track.
- Output is inspired by, not a transcription of, the source audio.
