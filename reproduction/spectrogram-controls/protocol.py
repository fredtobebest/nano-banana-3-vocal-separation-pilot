"""Frozen fixtures, STFT geometry, and requests for the Nano Banana 3 pilot."""

from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy import signal
from scipy.io import wavfile


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIXTURES = RESULTS / "fixtures"
RATE = 16000
FFT = 1024
HOP = 64
N = HOP * 511
T = np.arange(N) / RATE
FRAMES = np.arange(512) * HOP / RATE
FREQ = np.fft.rfftfreq(FFT, 1 / RATE)
WINDOW = signal.get_window("hann", FFT)
FLOOR = -80
GAP = (0.924, 1.124)
TONE = 1406.25
CHIRPS = [(0.560, 0.840, 2450, 3250), (1.212, 1.510, 3240, 2520)]

COMMON = (
    "This 1024 by 1024 input is an actual machine-readable grayscale audio STFT "
    "raster. Left to right is 0 to 2.044 seconds. Bottom to top is 0 to 7984.375 "
    "Hz, both axes linear. Black is -80 dBFS, white is 0 dBFS. Pixel coordinates "
    "are zero-based from the upper-left corner. Return one edited grayscale PNG "
    "with exactly the same canvas, time/frequency alignment and intensity calibration. "
    "Do not add labels, borders, texture, color, contrast changes, or shift or resize "
    "any existing signal. Keep pixels outside the requested changes identical. "
)
PROMPTS = {
    "copy": "Copy the input exactly, pixel for pixel, without making any edit.",
    "tone": (
        "Erase only the continuous unwanted thin horizontal tone at 1406.25 Hz, "
        "centered on rows y=842–843, from the left edge to the right edge. Replace "
        "its ridge and immediate leakage with local background. Preserve all other "
        "harmonic lines, including any that cross its row."
    ),
    "noise": (
        "Remove the stationary broadband white noise. It is the grain or gray "
        "background also present in the silent left and right margins. Preserve the "
        "brightness, widths, exact positions, onsets and tails of the musical "
        "harmonic ridges. The two margins should become as dark as possible."
    ),
    "gap": (
        "Repair the 200 ms dropout in the middle at 0.924–1.124 seconds (columns "
        "x=462–562). Continue the existing harmonic lines smoothly across the black "
        "gap at their original frequencies, widths and brightness. Preserve everything "
        "else and do not insert new notes or blur the edges."
    ),
    "chirp": (
        "Add exactly two thin birdlike frequency sweeps in the existing dark "
        "upper-middle area. First: rise linearly from 2450 Hz at 0.560 s "
        "(x=280, y=710) to 3250 Hz at 0.840 s (x=420, y=608). Second: fall "
        "linearly from 3240 Hz at 1.212 s (x=606, y=608) to 2520 Hz at "
        "1.510 s (x=755, y=700). Give each a smooth fade at both ends, peak "
        "gray level about 183 of 255 (-22.6 dBFS) and width around 7 image pixels, "
        "with no harmonics, vertical spikes, haze or other additions."
    ),
}
CASES = {"copy": "tone", "tone": "tone", "noise": "noise", "gap": "gap", "chirp": "chirp"}


def stft(x):
    return signal.stft(x, RATE, window=WINDOW, nperseg=FFT, noverlap=FFT-HOP)[2]


def istft(z):
    return signal.istft(z, RATE, window=WINDOW, nperseg=FFT, noverlap=FFT-HOP)[1][:N]


def magnitude_image(mag):
    db = 20 * np.log10(np.maximum(2 * mag[:-1], 10 ** (FLOOR / 20)))
    pixels = np.rint(255 * np.clip((db - FLOOR) / -FLOOR, 0, 1)).astype(np.uint8)
    return raster(pixels)


def raster(pixels):
    return Image.fromarray(pixels[::-1]).resize((1024, 1024), Image.Resampling.NEAREST).convert("RGB")


def roi(case):
    if case == "tone":
        return np.broadcast_to(np.abs(FREQ[:-1, None] - TONE) <= 62.5, (512, 512))
    if case == "gap":
        return np.broadcast_to((FRAMES >= GAP[0]) & (FRAMES <= GAP[1]), (512, 512))
    if case == "chirp":
        return (
            ((FREQ[:-1, None] >= 2200) & (FREQ[:-1, None] <= 3500))
            & (((FRAMES >= 0.528) & (FRAMES <= 0.872)) | ((FRAMES >= 1.180) & (FRAMES <= 1.542)))
        )
    return np.zeros((512, 512), dtype=bool)


def harmonic(freq, partials):
    return sum(a * np.sin(2 * np.pi * freq * i * T + i * 0.37) for i, a in enumerate(partials, 1))


def chirp_signal():
    out = np.zeros(N)
    for start, end, f0, f1 in CHIRPS:
        active = (T >= start) & (T < end)
        t = T[active] - start
        out[active] = 0.085 * signal.windows.tukey(len(t), 0.35) * signal.chirp(t, f0, end-start, f1)
    return out


def fixtures():
    melody = np.zeros(N)
    for start, duration, freq in [(0.33, 0.46, 312.5), (0.73, 0.43, 406.25),
                                   (1.10, 0.45, 515.625), (1.48, 0.34, 359.375)]:
        region = (T >= start) & (T < start + duration)
        envelope = signal.windows.tukey(np.count_nonzero(region), 0.36) * np.exp(-1.4 * (T[region]-start))
        melody[region] += envelope * harmonic(freq, (0.20, 0.11, 0.069, 0.041, 0.022))[region]
    hum = 0.11 * np.sin(2*np.pi*TONE*T + 0.4)
    noise = np.random.default_rng(30610).normal(0, 0.028, N)
    sustained = (0.83 + 0.17*np.sin(2*np.pi*1.3*T)) * harmonic(250, (0.206, 0.074, 0.059, 0.032))
    sustained += (0.80 + 0.20*np.cos(2*np.pi*0.74*T)) * harmonic(375, (0.117, 0.055, 0.028, 0.021))
    sustained *= signal.windows.tukey(N, 0.25)
    damaged = sustained.copy()
    inside = (T >= GAP[0]) & (T < GAP[1])
    damaged[inside] *= 1 - signal.windows.tukey(np.count_nonzero(inside), 0.06)
    backing = melody * 0.75
    return {
        "tone": (melody+hum, melody),
        "noise": (melody+noise, melody),
        "gap": (damaged, sustained),
        "chirp": (backing, backing+chirp_signal()),
    }


def write_wav(path, waveform):
    wavfile.write(path, RATE, np.asarray(waveform, dtype=np.float32))


def prepare():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for case, (source, target) in fixtures().items():
        for suffix, waveform in (("input", source), ("target", target)):
            write_wav(FIXTURES / f"{case}_{suffix}.wav", waveform)
            magnitude_image(abs(stft(waveform))).save(FIXTURES / f"{case}_{suffix}.png")
        if case in ("tone", "gap", "chirp"):
            raster(roi(case).astype(np.uint8) * 255).save(FIXTURES / f"{case}_mask.png")
    protocol = {task: {"fixture": case, "prompt": COMMON + PROMPTS[task]} for task, case in CASES.items()}
    (RESULTS / "prompts.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    prepare()
