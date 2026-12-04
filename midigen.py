#!/usr/bin/env python3
"""Analyze a playlist of audio files and generate MIDI inspired by it.

Pure standard library. WAV is read natively; other formats need `ffmpeg` on PATH.

  midigen.py analyze playlist.m3u -o profile.json
  midigen.py init-config -o config.json
  midigen.py generate profile.json -c config.json -o out.mid [--seed N]
  midigen.py demo            # synthesizes test audio, runs the full pipeline
"""
import argparse, cmath, json, math, os, random, shutil, struct, subprocess
import sys, tempfile, wave

librosa = np = None
HAVE_LIBROSA = None   # resolved lazily: importing can kill the process (SIGILL) on some CPUs


def librosa_available():
    """Probe the import in a subprocess so a crash can't take this process down."""
    global librosa, np, HAVE_LIBROSA
    if HAVE_LIBROSA is None:
        probe = subprocess.run([sys.executable, "-c", "import librosa, numpy"],
                               capture_output=True)
        HAVE_LIBROSA = probe.returncode == 0
        if not HAVE_LIBROSA and probe.returncode < 0:
            print("librosa import crashed (signal %d); likely a CPU/wheel mismatch"
                  % -probe.returncode, file=sys.stderr)
        if HAVE_LIBROSA:
            import librosa as _l, numpy as _n
            librosa, np = _l, _n
    return HAVE_LIBROSA


LIBROSA_MAX_SECONDS = 180

SR = 8000            # analysis sample rate
FRAME, HOP = 1024, 256
MAX_SECONDS = 90     # analyze at most this much of each track
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}

# Krumhansl-Kessler key profiles
MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "pentatonic_major": [0, 2, 4, 7, 9],
}


# ---------------------------------------------------------------- audio I/O
def read_playlist(path):
    if os.path.isdir(path):
        out = []
        for root, _, files in os.walk(path):
            out += [os.path.join(root, f) for f in sorted(files)
                    if os.path.splitext(f)[1].lower() in AUDIO_EXT]
        return out
    if os.path.splitext(path)[1].lower() in AUDIO_EXT:
        return [path]
    base = os.path.dirname(os.path.abspath(path))
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.lower().startswith("file") and "=" in line:   # .pls
                line = line.split("=", 1)[1]
            if not line or line.startswith("#") or line.startswith("["):
                continue
            out.append(line if os.path.isabs(line) else os.path.join(base, line))
    return out


def load_mono(path):
    """Return samples (floats) at SR Hz, mono."""
    tmp = None
    try:
        src = path
        if os.path.splitext(path)[1].lower() != ".wav":
            if not shutil.which("ffmpeg"):
                raise RuntimeError("ffmpeg required for non-WAV files")
            tmp = tempfile.mktemp(suffix=".wav")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "1",
                            "-ar", str(SR), "-t", str(MAX_SECONDS), tmp], check=True)
            src = tmp
        with wave.open(src, "rb") as w:
            ch, sw, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            raw = w.readframes(min(w.getnframes(), rate * MAX_SECONDS))
        if sw == 2:
            data = struct.unpack("<%dh" % (len(raw) // 2), raw)
            scale = 32768.0
        elif sw == 1:
            data, scale = [b - 128 for b in raw], 128.0
        else:
            raise RuntimeError("unsupported WAV sample width %d" % sw)
        mono = [sum(data[i:i + ch]) / (ch * scale) for i in range(0, len(data) - ch + 1, ch)]
        step = rate / SR
        if abs(step - 1) > 1e-6:   # crude average-decimation resample
            out = []
            for i in range(int(len(mono) / step)):
                a = int(i * step)
                seg = mono[a:max(a + 1, int((i + 1) * step))]
                out.append(sum(seg) / len(seg))
            mono = out
        return mono
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


# ---------------------------------------------------------------- DSP
def fft(x):
    n = len(x)
    if n == 1:
        return x
    ev, od = fft(x[0::2]), fft(x[1::2])
    t = [cmath.exp(-2j * math.pi * k / n) * od[k] for k in range(n // 2)]
    return [ev[k] + t[k] for k in range(n // 2)] + [ev[k] - t[k] for k in range(n // 2)]


def analyze_samples(x):
    win = [0.5 - 0.5 * math.cos(2 * math.pi * i / FRAME) for i in range(FRAME)]
    pc_of = {}
    for k in range(1, FRAME // 2):
        f = k * SR / FRAME
        if 60 <= f <= 2000:
            pc_of[k] = round(12 * math.log2(f / 440.0) + 69) % 12
    chroma = [0.0] * 12
    chroma_frames, flux, energy = [], [], []
    prev = None
    for s in range(0, len(x) - FRAME, HOP):
        seg = [x[s + i] * win[i] for i in range(FRAME)]
        mag = [abs(v) for v in fft(seg)[:FRAME // 2]]
        energy.append(sum(m * m for m in mag))
        flux.append(0.0 if prev is None else
                    sum(max(0.0, math.log1p(10 * m) - math.log1p(10 * p))
                        for m, p in zip(mag, prev)))
        prev = mag
        c = [0.0] * 12
        for k, pc in pc_of.items():
            c[pc] += mag[k]
        tot = sum(c) or 1.0
        c = [v / tot for v in c]
        chroma_frames.append(c)
        chroma = [a + b for a, b in zip(chroma, c)]
    return chroma, chroma_frames, flux, energy


def corr(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return num / den if den else 0.0


def estimate_key(chroma):
    best = (-2, 0, "major")
    for tonic in range(12):
        # rotate so index 0 is the candidate tonic
        rot = chroma[tonic:] + chroma[:tonic]
        for mode, prof in (("major", MAJOR), ("minor", MINOR)):
            r = corr(rot, prof)
            if r > best[0]:
                best = (r, tonic, mode)
    return best[1], best[2], best[0]


def estimate_tempo(flux):
    fps = SR / HOP
    if len(flux) < 100:
        return 120.0, 0.0
    m = sum(flux) / len(flux)
    f = [v - m for v in flux]
    scores = {}
    for bpm in range(60, 181):
        lag = fps * 60.0 / bpm
        l0 = int(lag)
        frac = lag - l0
        r = sum(f[i] * (f[i + l0] * (1 - frac) + f[i + l0 + 1] * frac)
                for i in range(len(f) - l0 - 1))
        # mild prior favouring ~115 BPM to resolve octave errors
        scores[bpm] = r * math.exp(-0.5 * (math.log2(bpm / 115.0) / 0.9) ** 2)
    best = max(scores, key=scores.get)
    conf = scores[best] / (max(abs(v) for v in scores.values()) or 1)
    return float(best), max(0.0, conf)


def rhythm_profile(flux, bpm, fps=SR / HOP):
    """Onset strength per 16th-note step in a 4/4 bar, plus onset density."""
    step = fps * 60.0 / bpm / 4.0
    if not flux:
        return [1 / 16] * 16, 0.0
    n_total = int(len(flux) / step) - 2
    # choose the grid phase (within one bar) that collects the most onset energy
    best_phase, best_sum = 0, -1.0
    for p in range(int(step * 16)):
        tot = sum(flux[int(p + k * step)] for k in range(n_total) if int(p + k * step) < len(flux))
        if tot > best_sum:
            best_phase, best_sum = p, tot
    grid, cnt, hits = [0.0] * 16, [0] * 16, 0
    thr = sorted(flux)[int(len(flux) * 0.7)]
    n = max(0, int((len(flux) - best_phase) / step) - 1)
    for k in range(n):
        v = flux[min(len(flux) - 1, int(best_phase + k * step))]
        grid[k % 16] += v
        cnt[k % 16] += 1
        hits += v > thr
    grid = [g / c if c else 0 for g, c in zip(grid, cnt)]
    mx = max(grid) or 1
    return [g / mx for g in grid], hits / max(n, 1)


def chord_progression(chroma_frames, tonic, mode, bpm, fps=SR / HOP):
    """Most likely diatonic triad per bar -> list of scale-degree indexes (0-6)."""
    bar = max(1, int(fps * 60.0 / bpm * 4))
    scale = SCALES[mode]
    tri = [[scale[d] % 12, scale[(d + 2) % 7] % 12, scale[(d + 4) % 7] % 12] for d in range(7)]
    prog = []
    for s in range(0, len(chroma_frames) - bar + 1, bar):
        c = [0.0] * 12
        for fr in chroma_frames[s:s + bar]:
            c = [a + b for a, b in zip(c, fr)]
        rot = c[tonic:] + c[:tonic]
        prog.append(max(range(7), key=lambda d: sum(rot[p] for p in tri[d])))
    return prog


def analyze_track_librosa(path):
    """Higher-accuracy analysis: beat tracking, CQT chroma on the harmonic part."""
    LHOP = 512
    y, sr = librosa.load(path, sr=22050, mono=True, duration=LIBROSA_MAX_SECONDS)
    if len(y) < sr * 5:
        raise RuntimeError("track too short")
    y_h, y_p = librosa.effects.hpss(y)
    tempo, _ = librosa.beat.beat_track(y=y_p, sr=sr, hop_length=LHOP)
    bpm = float(np.atleast_1d(tempo)[0])
    while bpm < 60:
        bpm *= 2
    while bpm > 180:
        bpm /= 2
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=LHOP)
    pulse = librosa.beat.plp(onset_envelope=env, sr=sr, hop_length=LHOP)
    tconf = float(np.clip(np.mean(pulse), 0, 1))
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=LHOP)
    frames = (chroma / (chroma.sum(axis=0, keepdims=True) + 1e-9)).T.tolist()
    total = chroma.sum(axis=1).tolist()
    tonic, mode, kconf = estimate_key(total)
    fps = sr / LHOP
    grid, density = rhythm_profile(env.tolist(), bpm, fps)
    prog = chord_progression(frames, tonic, mode, bpm, fps)
    rms = librosa.feature.rms(y=y, hop_length=LHOP)[0]
    dyn = float(np.std(rms) / (np.mean(rms) + 1e-9))
    tot = sum(total) or 1.0
    return {
        "file": os.path.basename(path), "bpm": bpm, "tempo_confidence": round(tconf, 3),
        "tonic": tonic, "tonic_name": NOTE_NAMES[tonic], "mode": mode,
        "key_confidence": round(kconf, 3), "rhythm_grid": [round(g, 3) for g in grid],
        "onset_density": round(density, 3), "dynamics": round(dyn, 3),
        "chroma": [round(c / tot, 4) for c in total], "progression": prog,
    }


def analyze_track(path, backend="builtin"):
    if backend == "librosa":
        return analyze_track_librosa(path)
    x = load_mono(path)
    if len(x) < SR * 5:
        raise RuntimeError("track too short")
    chroma, frames, flux, energy = analyze_samples(x)
    tonic, mode, kconf = estimate_key(chroma)
    bpm, tconf = estimate_tempo(flux)
    grid, density = rhythm_profile(flux, bpm)
    prog = chord_progression(frames, tonic, mode, bpm)
    me = sum(energy) / len(energy)
    dyn = math.sqrt(sum((e - me) ** 2 for e in energy) / len(energy)) / (me or 1)
    tot = sum(chroma) or 1.0
    return {
        "file": os.path.basename(path), "bpm": bpm, "tempo_confidence": round(tconf, 3),
        "tonic": tonic, "tonic_name": NOTE_NAMES[tonic], "mode": mode,
        "key_confidence": round(kconf, 3), "rhythm_grid": [round(g, 3) for g in grid],
        "onset_density": round(density, 3), "dynamics": round(dyn, 3),
        "chroma": [round(c / tot, 4) for c in chroma], "progression": prog,
    }


def aggregate(tracks):
    ws = [max(t["tempo_confidence"], 0.05) for t in tracks]
    wsum = sum(ws)
    bpm = sum(t["bpm"] * w for t, w in zip(tracks, ws)) / wsum
    grid = [sum(t["rhythm_grid"][i] * w for t, w in zip(tracks, ws)) / wsum for i in range(16)]
    modes = {}
    for t in tracks:
        modes[t["mode"]] = modes.get(t["mode"], 0) + max(t["key_confidence"], 0.01)
    mode = max(modes, key=modes.get)
    tonics = {}
    for t in tracks:
        if t["mode"] == mode:
            tonics[t["tonic"]] = tonics.get(t["tonic"], 0) + 1
    tonic = max(tonics, key=tonics.get)
    # chord-degree transitions, expressed relative to the chosen mode's tonic.
    # Tracks in a different key are transposed only if they share the mode.
    trans = [[0.0] * 7 for _ in range(7)]
    for t in tracks:
        if t["mode"] != mode:
            continue
        p = t["progression"]
        for a, b in zip(p, p[1:]):
            trans[a][b] += 1
    return {
        "tracks": tracks, "bpm": round(bpm, 1), "tonic": tonic,
        "tonic_name": NOTE_NAMES[tonic], "mode": mode, "rhythm_grid": grid,
        "onset_density": sum(t["onset_density"] for t in tracks) / len(tracks),
        "dynamics": sum(t["dynamics"] for t in tracks) / len(tracks),
        "chord_transitions": trans,
        # rotate each track's chroma to the shared tonic so pitch weights agree
        "chroma": [sum(t["chroma"][(i + t["tonic"]) % 12] for t in tracks) / len(tracks)
                   for i in range(12)],
    }


# ---------------------------------------------------------------- MIDI out
def vlq(n):
    b = [n & 0x7F]
    n >>= 7
    while n:
        b.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(b))


def write_midi(path, tracks, bpm, ppq=480):
    """tracks: list of (name, channel, program, [(start_tick, dur_tick, pitch, vel)])."""
    chunks = []
    for i, (name, ch, prog, notes) in enumerate(tracks):
        ev = []
        for s, d, p, v in notes:
            ev.append((s, 1, bytes([0x90 | ch, p, v])))
            ev.append((s + max(d, 1), 0, bytes([0x80 | ch, p, 0])))
        ev.sort(key=lambda e: (e[0], e[1]))
        data = bytearray()
        if i == 0:
            data += b"\x00\xff\x51\x03" + int(60_000_000 / bpm).to_bytes(3, "big")
            data += b"\x00\xff\x58\x04\x04\x02\x18\x08"
        nm = name.encode()
        data += b"\x00\xff\x03" + vlq(len(nm)) + nm
        if ch != 9:
            data += bytes([0x00, 0xC0 | ch, prog])
        t = 0
        for tick, _, msg in ev:
            data += vlq(tick - t) + msg
            t = tick
        data += b"\x00\xff\x2f\x00"
        chunks.append(b"MTrk" + struct.pack(">I", len(data)) + bytes(data))
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ppq) + b"".join(chunks))


# ---------------------------------------------------------------- generator
DEFAULT_CONFIG = {
    "bars": 16,
    "seed": None,
    "bpm": None,                 # null = use analyzed tempo
    "bpm_scale": 1.0,            # e.g. 0.5 for half-time
    "key": None,                 # e.g. "A"; null = analyzed
    "mode": None,                # major/minor/dorian/mixolydian/pentatonic_*; null = analyzed
    "swing": 0.0,                # 0..0.5, delays off-beat 16ths
    "humanize": 0.15,            # 0..1 timing/velocity jitter
    "influence": 0.8,            # 0..1 how strongly the playlist shapes rhythm/chords/pitches
    "density": 1.0,              # multiplier on note density
    "source_tracks": None,       # list of filenames to learn from; null = all
    "layers": {
        "drums":  {"enabled": True, "velocity": 100},
        "bass":   {"enabled": True, "velocity": 96, "octave": 2, "program": 33},
        "chords": {"enabled": True, "velocity": 80, "octave": 4, "program": 4,
                   "voicing": "triad", "style": "sustain"},   # style: sustain|arp|rhythm
        "melody": {"enabled": True, "velocity": 92, "octave": 5, "program": 81,
                   "range": 12, "leap_probability": 0.2, "rest_probability": 0.2},
    },
}


def merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def pick(rng, weights):
    tot = sum(weights)
    if tot <= 0:
        return rng.randrange(len(weights))
    r = rng.uniform(0, tot)
    for i, w in enumerate(weights):
        r -= w
        if r <= 0:
            return i
    return len(weights) - 1


def generate(profile, cfg, seed=None):
    cfg = merge(DEFAULT_CONFIG, cfg)
    if cfg["source_tracks"]:
        sel = [t for t in profile["tracks"] if t["file"] in cfg["source_tracks"]]
        if not sel:
            raise SystemExit("no tracks match source_tracks")
        profile = aggregate(sel)
    seed = seed if seed is not None else cfg["seed"]
    if seed is None:
        seed = random.randrange(1 << 31)
    rng = random.Random(seed)
    infl = cfg["influence"]
    bpm = cfg["bpm"] or profile["bpm"] * cfg["bpm_scale"]
    tonic = NOTE_NAMES.index(cfg["key"]) if cfg["key"] else profile["tonic"]
    mode = cfg["mode"] or profile["mode"]
    if mode not in SCALES:
        raise SystemExit("unknown mode %r; choose from %s" % (mode, ", ".join(SCALES)))
    scale = SCALES[mode]
    cscale = scale if len(scale) == 7 else SCALES["minor" if "minor" in mode else "major"]
    STEP, BAR = 120, 1920
    bars = cfg["bars"]
    L = cfg["layers"]
    dens = cfg["density"]
    grid = [infl * g + (1 - infl) * (1.0 if i % 4 == 0 else 0.4 if i % 2 == 0 else 0.2)
            for i, g in enumerate(profile["rhythm_grid"])]
    busy = min(1.0, 0.3 + profile["onset_density"]) * dens

    def tpos(bar, step):
        t = bar * BAR + step * STEP
        if step % 2 == 1:
            t += int(cfg["swing"] * STEP * 2)
        j = int(cfg["humanize"] * 12)
        return max(0, t + (rng.randint(-j, j) if j else 0))

    def vel(base, accent=0.0):
        j = int(cfg["humanize"] * 14)
        return max(1, min(127, int(base * (0.85 + 0.3 * accent)) + (rng.randint(-j, j) if j else 0)))

    # chord progression: Markov chain trained on the playlist's chord transitions
    trans = profile["chord_transitions"]
    prog, cur = [], 0
    for b in range(bars):
        if b % 4 == 0 and b:
            cur = 0 if rng.random() < 0.6 else cur
        prog.append(cur)
        w = [infl * trans[cur][j] + (1 - infl) * (1.0 if j in (0, 3, 4, 5) else 0.2) + 0.05
             for j in range(7)]
        cur = pick(rng, w)
    if bars >= 2:  # closing cadence
        prog[-1] = 0
        prog[-2] = 4 if rng.random() < 0.7 else 3

    def deg_pitch(degree, octave):
        n = len(cscale)
        return 12 * (octave + 1) + tonic + cscale[degree % n] + 12 * (degree // n)

    out = []
    if L["drums"]["enabled"]:  # GM channel 10
        notes, v = [], L["drums"]["velocity"]
        for b in range(bars):
            fill = (b % 4 == 3)
            for s in range(16):
                g = grid[s]
                if s in (0, 8) and (s == 0 or rng.random() < 0.7 + 0.3 * g):
                    notes.append((tpos(b, s), 100, 36, vel(v, 1)))
                elif s in (4, 12):
                    notes.append((tpos(b, s), 100, 38, vel(v, 0.9)))
                elif s % 2 == 0 and rng.random() < g * busy * 0.5:
                    notes.append((tpos(b, s), 100, 36, vel(v * 0.8, g)))
                if s % 2 == 0 or rng.random() < g * busy * 0.6:
                    notes.append((tpos(b, s), 60, 42, vel(v * 0.65, 1 if s % 4 == 0 else 0.3)))
                if fill and s >= 12 and rng.random() < 0.7:
                    notes.append((tpos(b, s), 100, rng.choice([45, 47, 50]), vel(v * 0.9, 0.8)))
        out.append(("Drums", 9, 0, notes))

    if L["bass"]["enabled"]:
        c, notes = L["bass"], []
        for b in range(bars):
            root = deg_pitch(prog[b], c["octave"])
            for s in range(16):
                if s == 0 or (s % 2 == 0 and rng.random() < grid[s] * busy * 0.55):
                    p = root if s == 0 or rng.random() < 0.6 else root + rng.choice([7, 12])
                    notes.append((tpos(b, s), STEP * rng.choice([1, 2, 3]), p, vel(c["velocity"], grid[s])))
        out.append(("Bass", 0, c["program"], notes))

    if L["chords"]["enabled"]:
        c, notes = L["chords"], []
        for b in range(bars):
            d = prog[b]
            ch = [deg_pitch(d + o, c["octave"]) for o in (0, 2, 4)]
            if c["voicing"] == "seventh":
                ch.append(deg_pitch(d + 6, c["octave"]))
            if rng.random() < 0.3:
                ch[0] += 12
            ch.sort()
            if c["style"] == "sustain":
                notes += [(tpos(b, 0), BAR - 40, p, vel(c["velocity"])) for p in ch]
            elif c["style"] == "arp":
                notes += [(tpos(b, s), STEP, ch[s % len(ch)] + (12 if s % 8 >= 4 else 0),
                           vel(c["velocity"], grid[s])) for s in range(16)]
            else:
                for s in sorted(range(16), key=lambda i: -grid[i])[:max(2, int(8 * busy))]:
                    notes += [(tpos(b, s), STEP * 2, p, vel(c["velocity"], grid[s])) for p in ch]
        out.append(("Chords", 1, c["program"], notes))

    if L["melody"]["enabled"]:
        c, notes = L["melody"], []
        chroma = profile["chroma"]   # relative to tonic
        base = 12 * (c["octave"] + 1) + tonic
        lo, hi = base, base + c["range"]
        cur, motif = base, None
        for b in range(bars):
            if b % 4 == 0 or motif is None:   # new 4-bar phrase rhythm
                motif = [(s % 4 == 0 and rng.random() > c["rest_probability"]) or
                         rng.random() < grid[s] * busy * 0.5 * (1 - c["rest_probability"])
                         for s in range(16)]
            elif b % 4 == 3:                  # variation on the last bar
                motif = [m if rng.random() > 0.2 else not m for m in motif]
            chord_pcs = {(tonic + cscale[(prog[b] + o) % 7]) % 12 for o in (0, 2, 4)}
            last = None
            for s in range(16):
                if not motif[s]:
                    continue
                cands = []
                for p in range(lo, hi + 1):
                    rel = (p - tonic) % 12
                    if rel not in scale:
                        continue
                    w = infl * chroma[rel] + (1 - infl) / 12 + 0.01
                    if rng.random() > c["leap_probability"]:
                        w *= math.exp(-abs(p - cur) / 3.0)
                    if s % 4 == 0 and p % 12 in chord_pcs:
                        w *= 4
                    cands.append((p, w))
                cur = cands[pick(rng, [w for _, w in cands])][0]
                notes.append([tpos(b, s), STEP, cur, vel(c["velocity"], grid[s])])
                if last is not None:
                    notes[last][1] = max(STEP, min(STEP * 4, notes[-1][0] - notes[last][0] - 10))
                last = len(notes) - 1
            if last is not None:
                notes[last][1] = STEP * 2
        out.append(("Melody", 2, c["program"], [tuple(x) for x in notes]))

    return out, bpm, {"seed": seed, "key": NOTE_NAMES[tonic], "mode": mode,
                      "bpm": round(bpm, 1), "progression": [d + 1 for d in prog]}


# ---------------------------------------------------------------- CLI
def cmd_analyze(a):
    backend = getattr(a, "backend", "auto")
    if backend == "librosa" and not librosa_available():
        sys.exit("librosa backend unavailable (not installed or crashes on this CPU); use --backend builtin")
    if backend == "auto":
        backend = "librosa" if librosa_available() else "builtin"
    print("backend:", backend, file=sys.stderr)
    results = []
    for f in read_playlist(a.playlist):
        try:
            print("analyzing", f, file=sys.stderr)
            r = analyze_track(f, backend)
            print("  -> %.0f BPM, %s %s" % (r["bpm"], r["tonic_name"], r["mode"]), file=sys.stderr)
            results.append(r)
        except Exception as e:
            print("  skipped: %s" % e, file=sys.stderr)
    if not results:
        sys.exit("no tracks could be analyzed")
    with open(a.output, "w") as fh:
        json.dump(aggregate(results), fh, indent=2)
    print("wrote", a.output)


def cmd_init(a):
    with open(a.output, "w") as fh:
        json.dump(DEFAULT_CONFIG, fh, indent=2)
    print("wrote", a.output)


def cmd_generate(a):
    with open(a.profile) as fh:
        profile = json.load(fh)
    cfg = {}
    if a.config:
        with open(a.config) as fh:
            cfg = json.load(fh)
    if a.bars:
        cfg["bars"] = a.bars
    tr, bpm, info = generate(profile, cfg, a.seed)
    write_midi(a.output, tr, bpm)
    print("wrote %s  %s" % (a.output, json.dumps(info)))


def synth_wav(path, bpm=110, secs=24):
    """Synthetic A-minor loop (kick/snare + Am F C G) used by `demo`."""
    n = SR * secs
    buf = [0.0] * n
    beat = 60.0 / bpm
    chords = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]
    for i in range(int(secs / beat)):
        t0 = int(i * beat * SR)
        for j in range(min(int(0.12 * SR), n - t0)):
            buf[t0 + j] += 0.9 * math.sin(2 * math.pi * 90 * j / SR) * math.exp(-j / (0.03 * SR))
        if i % 2 == 1:
            for j in range(min(int(0.08 * SR), n - t0)):
                buf[t0 + j] += 0.4 * (random.random() * 2 - 1) * math.exp(-j / (0.02 * SR))
    bar = beat * 4
    for b in range(int(secs / bar)):
        s0 = int(b * bar * SR)
        for p in chords[b % 4]:
            f = 440 * 2 ** ((p + 12 - 69) / 12)
            for j in range(min(int(bar * SR), n - s0)):
                buf[s0 + j] += 0.15 * math.sin(2 * math.pi * f * j / SR)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", max(-32767, min(32767, int(v * 20000)))) for v in buf))


def cmd_demo(a):
    d = tempfile.mkdtemp()
    random.seed(1)
    synth_wav(os.path.join(d, "a.wav"), 110)
    synth_wav(os.path.join(d, "b.wav"), 100)
    prof = os.path.join(d, "profile.json")
    cmd_analyze(argparse.Namespace(playlist=d, output=prof))
    cmd_generate(argparse.Namespace(profile=prof, config=None, output=a.output, seed=42, bars=8))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("analyze"); x.add_argument("playlist"); x.add_argument("-o", "--output", default="profile.json")
    x.add_argument("--backend", choices=["auto", "librosa", "builtin"], default="auto",
                   help="analysis engine; auto uses librosa when installed"); x.set_defaults(f=cmd_analyze)
    x = s.add_parser("init-config"); x.add_argument("-o", "--output", default="config.json"); x.set_defaults(f=cmd_init)
    x = s.add_parser("generate"); x.add_argument("profile"); x.add_argument("-c", "--config")
    x.add_argument("-o", "--output", default="out.mid"); x.add_argument("--seed", type=int); x.add_argument("--bars", type=int); x.set_defaults(f=cmd_generate)
    x = s.add_parser("demo"); x.add_argument("-o", "--output", default="demo.mid"); x.set_defaults(f=cmd_demo)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
