"""Select four excerpts before inference and create exact additive ground truth."""

from pathlib import Path
import json
import subprocess

import numpy as np
from PIL import Image
from scipy import signal
from scipy.io import wavfile

from fetch_sources import SELECTED, SOURCES


ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
MODEL_RATE = 44100
RATE = 16000
WINDOW = 1024
HOP = 160
BINS = 512
N = (BINS-1)*HOP
N_NATIVE = round(N*MODEL_RATE/RATE)
DURATION = N / RATE
FREQ = np.fft.rfftfreq(WINDOW, 1/RATE)
TIME = np.arange(BINS)*HOP/RATE
FLOOR = -78.0
CASES = {
    "T1": ("Hydrogen", 2, 3.0),
    "T2": ("Lithium", 3, 0.0),
    "T3": ("Sodium", 5, -3.0),
    "R": ("Rubidium", 3, 0.0),
}
HANN = signal.get_window("hann", WINDOW)


def stft(x):
    return signal.stft(x, fs=RATE, window=HANN, nperseg=WINDOW, noverlap=WINDOW-HOP)[2]


def istft(z):
    return signal.istft(z, fs=RATE, window=HANN, nperseg=WINDOW, noverlap=WINDOW-HOP)[1][:N]


def resample(x):
    return signal.resample_poly(x, RATE//100, MODEL_RATE//100, axis=0)[:N]


def dbfs(z):
    return 20*np.log10(np.maximum(2*np.abs(z), 10**(FLOOR/20)))


def png(x, path):
    spec = np.clip((dbfs(stft(x)[:BINS])-FLOOR)/-FLOOR, 0, 1)
    grid = np.rint(255*spec).astype(np.uint8)[::-1]
    Image.fromarray(grid).resize((1024, 1024), Image.Resampling.NEAREST).convert("RGB").save(path)


def wav(p, rate, x):
    wavfile.write(p, rate, np.asarray(x, dtype=np.float32))


def decode(path, rate=MODEL_RATE):
    result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
                             "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], check=True, stdout=subprocess.PIPE)
    return np.frombuffer(result.stdout, dtype="<f4")


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float)**2)))


def choose(stems, count):
    lead = stems["VOX LEAD"]
    inst = {name: x for name, x in stems.items() if "VOX" not in name}
    scale = {name: max(1e-6, float(np.max(np.abs(x)))) for name, x in inst.items()}
    candidates = []
    for start in np.arange(1.0, len(lead)/MODEL_RATE-DURATION, 0.5):
        i = round(start*MODEL_RATE)
        vocal = lead[i:i+N_NATIVE]
        active = (np.sqrt(np.mean(vocal[:(len(vocal)//882)*882].reshape(-1,882)**2, axis=1)) > 0.009).mean()
        lead_rms = rms(vocal)
        if lead_rms < 0.013 or active < 0.52:
            continue
        usable = []
        for name, x in inst.items():
            if len(x) < i+N_NATIVE:
                continue
            level = rms(x[i:i+N_NATIVE])
            if level >= max(0.0025, scale[name]*0.012):
                usable.append((name, level))
        usable.sort(key=lambda t: (-t[1], t[0]))
        if not usable:
            continue
        # Include a percussion track when available, and preserve a dense arrangement for T3.
        rhythmic = [p for p in usable if any(k in p[0] for k in ("DRUM", "KICK", "BEAT", "HH", "SN", "HATS"))]
        melodic = [p for p in usable if p not in rhythmic]
        selected = [rhythmic[0], melodic[0]] if rhythmic and melodic else usable[:1]
        selected += [p for p in usable if p not in selected][:max(0,count-len(selected))]
        dynamic = min(v for _,v in selected)/max(v for _,v in selected)
        score = len(selected)*4 + 2*bool(rhythmic and melodic) + 2*active + min(lead_rms*8,0.7) + 0.6*dynamic
        candidates.append((score, float(start), [name for name,_ in selected], float(active)))
    if not candidates:
        raise RuntimeError("No usable singer-plus-accompaniment interval found")
    return max(candidates, key=lambda item: (item[0], -item[1]))


def prepare():
    FIXTURES.mkdir(exist_ok=True)
    manifest = []
    files = json.loads((SOURCES / "downloads.json").read_text(encoding="utf-8"))
    for ident, (track, count, target_ratio) in CASES.items():
        rows = {r["name"].split("_Stem_",1)[1][:-4]:r for r in files if f".{track}_Stem_" in r["name"] and "sha256" in r}
        stems = {name:decode(SOURCES / row["name"]) for name,row in rows.items() if name in SELECTED[track]}
        _, start, names, active = choose(stems, count)
        i = round(start * MODEL_RATE)
        take = slice(i,i+N_NATIVE)
        v = np.asarray(stems["VOX LEAD"][take], dtype=float)
        vocal_names = ["VOX LEAD"]
        # Include a known backing-vocal track only when it is active and independently labelled.
        for name, x in stems.items():
            if name.startswith("BGVOX") and len(x) >= i+N_NATIVE and rms(x[take]) > 0.008:
                v += x[take]
                vocal_names.append(name)
        a = np.sum([stems[name][take] for name in names], axis=0, dtype=float)
        fade = np.ones(N_NATIVE)
        edge = round(0.020*MODEL_RATE)
        fade[:edge] = np.linspace(0,1,edge)
        fade[-edge:] = np.linspace(1,0,edge)
        v, a = v*fade, a*fade
        inst_gain = rms(v) / (rms(a)*10**(target_ratio/20))
        a *= inst_gain
        peak_gain = 0.84 / np.max(np.abs(v+a))
        peak_gain = min(peak_gain, 0.95/max(np.max(np.abs(v)), np.max(np.abs(a))))
        v, a = v*peak_gain, a*peak_gain
        v16, a16 = resample(v), resample(a)
        wav(FIXTURES / f"{ident}_mix_44k.wav", MODEL_RATE, v+a)
        for label, value in (("vocals", v16), ("accomp", a16), ("mix", v16+a16)):
            wav(FIXTURES / f"{ident}_{label}.wav", RATE, value)
            png(value, FIXTURES / f"{ident}_{label}.png")
        manifest.append({"id":ident, "track":track, "artist":"Software-Entwicklungskit", "license":"CC0-1.0",
                         "start_s":start, "end_s":start+DURATION, "lead_active_fraction":active,
                         "voice_to_accompaniment_db":20*np.log10(rms(v16)/rms(a16)), "inst_gain":inst_gain,
                         "common_gain":peak_gain, "voice_stems":[rows[s] for s in vocal_names],
                         "accompaniment_stems":[rows[s] for s in names]})
        print(ident, track, start, vocal_names, names, round(active,2), flush=True)
    (FIXTURES / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare()
