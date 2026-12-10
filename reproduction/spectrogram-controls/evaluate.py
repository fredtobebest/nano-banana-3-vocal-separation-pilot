"""Score captured images and traditional baselines against the synthetic references."""

import argparse
import csv
import io
import json
from hashlib import sha256

import numpy as np
from PIL import Image, JpegImagePlugin
from scipy import signal

from protocol import CASES, CHIRPS, FIXTURES, FLOOR, FRAMES, FREQ, GAP, N, RATE, RESULTS, T, TONE
from protocol import chirp_signal, fixtures, istft, roi, stft, write_wav


EPS = 1e-15
GAP_T = (T >= GAP[0]) & (T < GAP[1])
NOISE_ONLY = (T > 0.045) & ((T < 0.28) | ((T > 1.865) & (T < 2.0)))


def energy(x):
    return float(np.sum(np.abs(x)**2))


def db(a, b):
    return float(10*np.log10((a + EPS)/(b + EPS)))


def snr(target, estimate):
    return db(energy(target), energy(target-estimate))


def si_sdr(target, estimate):
    target, estimate = target-target.mean(), estimate-estimate.mean()
    projected = target * (target @ estimate) / (energy(target) + EPS)
    return db(energy(projected), energy(estimate-projected))


def pixels(image):
    if image.size != (1024, 1024):
        raise ValueError(f"expected 1024x1024, got {image.size}; no silent resize")
    rgba = image.convert("RGBA")
    if rgba.getchannel("A").getextrema() != (255, 255):
        raise ValueError("transparent output has no unique magnitude; reject")
    rgb = np.asarray(rgba.convert("RGB"))
    gray = np.asarray(rgba.convert("L"), dtype=float)
    grid = gray.reshape(512, 2, 512, 2).mean(axis=(1, 3))[::-1]
    return gray, grid, np.count_nonzero(np.ptp(rgb, axis=-1)) * 100 / gray.size


def amplitudes(grid):
    return np.where(grid > 0, 0.5 * 10 ** ((FLOOR + grid*(-FLOOR/255))/20), 0)


def reconstruct(source_z, out_mag, case, patch):
    if patch:
        out_mag = np.where(roi(case), out_mag, abs(source_z[:-1]))
    angle = np.angle(source_z)
    desired = np.vstack([out_mag, abs(source_z[-1:])])
    mixed = desired * np.exp(1j*angle)
    if case not in ("gap", "chirp"):
        return istft(mixed)

    wanted = np.pad(roi(case), ((0, 1), (0, 0)))
    if case == "gap":
        free_phase = wanted & (FRAMES > GAP[0]+0.016) & (FRAMES < GAP[1]-0.016)
    else:
        free_phase = wanted & (desired > abs(source_z))
    rng = np.random.default_rng(705)
    random_phase = np.exp(1j * rng.uniform(-np.pi, np.pi, desired.shape))
    meaningful_phase = abs(source_z) > np.maximum(0.00005, desired*0.15)
    mixed[free_phase & ~meaningful_phase] = (desired * random_phase)[free_phase & ~meaningful_phase]
    locked = mixed.copy()
    source = istft(source_z)
    for _ in range(64):
        current = istft(mixed)
        if patch and case == "gap":
            current[~GAP_T] = source[~GAP_T]
        phase = np.exp(1j * np.angle(stft(current)))
        mixed = np.where(free_phase, desired * phase, locked)
    waveform = istft(mixed)
    if patch and case == "gap":
        weight = signal.windows.tukey(np.count_nonzero(GAP_T), 0.08)
        waveform[GAP_T] = source[GAP_T] + weight*(waveform[GAP_T]-source[GAP_T])
        waveform[~GAP_T] = source[~GAP_T]
    return waveform


def griffin_lim(mag):
    phase = np.exp(1j*np.random.default_rng(705).uniform(-np.pi, np.pi, mag.shape))
    for _ in range(128):
        phase = np.exp(1j*np.angle(stft(istft(mag*phase))))
    return istft(mag*phase)


def bridge_gap(source):
    start, end = np.flatnonzero(GAP_T)[[0, -1]]
    end += 1
    ctx = int(0.028 * RATE)
    lags = np.arange(end-start+ctx, end-start+ctx+int(0.12*RATE))
    windows = np.lib.stride_tricks.sliding_window_view(source, ctx)

    def best_lag(query, options):
        scores = (options @ query) / np.sqrt(np.sum(options**2, axis=1)*energy(query) + EPS)
        return lags[np.argmax(scores)]

    left_lag = best_lag(source[start-ctx:start], windows[start-ctx-lags])
    right_lag = best_lag(source[end:end+ctx], windows[end+lags])
    left = source[start-left_lag:end-left_lag]
    right = source[start+right_lag:end+right_lag]
    mix = (1-np.cos(np.linspace(0, np.pi, end-start)))/2
    out = source.copy()
    out[start:end] = (1-mix)*left + mix*right
    return out


def spectral_subtraction(source, oversubtraction, power_floor):
    z = stft(source)
    sample = ((FRAMES >= 0.04) & (FRAMES <= 0.26)) | ((FRAMES >= 1.87) & (FRAMES <= 2.00))
    profile = np.mean(abs(z[:, sample])**2, axis=1, keepdims=True)
    gain = np.sqrt(np.maximum(power_floor, 1 - oversubtraction * profile/np.maximum(abs(z)**2, EPS)))
    return istft(z*gain)


def traditional(case, source):
    if case == "tone":
        b, a = signal.iirnotch(TONE, 35, fs=RATE)
        return signal.filtfilt(b, a, source)
    if case == "noise":
        return spectral_subtraction(source, oversubtraction=1.20, power_floor=0.01)
    if case == "gap":
        return bridge_gap(source)
    if case == "chirp":
        return source + chirp_signal()
    return source.copy()


def tone_power(x):
    inner = (T > 0.10) & (T < 1.94)
    phase = np.exp(-2j*np.pi*TONE*T[inner])
    w = signal.windows.hann(np.count_nonzero(inner))
    return float(abs(np.sum(x[inner]*w*phase)/w.sum())**2)


def ridge_metrics(residual):
    mag = abs(stft(residual))
    reference = abs(stft(chirp_signal()))
    bins = np.flatnonzero((FREQ >= 2200) & (FREQ <= 3500))
    errors = []
    onsets = []
    n_total = 0
    for start, end, f0, f1 in CHIRPS:
        frames = np.flatnonzero((FRAMES >= start-0.048) & (FRAMES <= end+0.048))
        center_time = (FRAMES[frames] >= start+0.10*(end-start)) & (FRAMES[frames] <= end-0.10*(end-start))
        indices = bins[mag[bins][:, frames].argmax(axis=0)]
        center = mag[indices, frames]
        lo, hi = mag[indices-1, frames], mag[indices+1, frames]
        delta = np.clip(0.5*(lo-hi)/np.minimum(lo-2*center+hi, -EPS), -0.5, 0.5)
        pred = FREQ[indices] + delta*(FREQ[1]-FREQ[0])
        true = f0 + (f1-f0)*np.clip((FRAMES[frames]-start)/(end-start), 0, 1)
        detected = center >= 0.5*10**(-40/20)
        deviation = np.abs(pred-true)
        errors.extend(deviation[detected & center_time])
        n_total += np.count_nonzero(center_time)
        tracking = detected & (deviation <= 50)
        starts = np.flatnonzero(np.convolve(tracking.astype(int), np.ones(4, dtype=int), mode="valid") == 4)
        ref_tracking = reference[bins][:, frames].max(axis=0) >= 0.5*10**(-40/20)
        ref_start = np.flatnonzero(ref_tracking)[0]
        if starts.size:
            onsets.append(1000 * abs(FRAMES[frames[starts[0]]] - FRAMES[frames[ref_start]]))
    errors = np.array(errors)
    return {
        "chirp_ridge_detect_pct": 100*len(errors)/n_total,
        "chirp_within_50hz_pct": 100*np.count_nonzero(errors <= 50)/n_total,
        "chirp_med_abs_hz_detected": float(np.median(errors)) if len(errors) else None,
        "chirp_onsets_detected": len(onsets),
        "chirp_onset_mae_ms": float(np.mean(onsets)) if onsets else None,
    }


def evaluate_audio(case, source, target, y):
    edit_roi = roi(case)
    wanted = stft(target)[:-1]
    measured = stft(y)[:-1]
    original = stft(source)[:-1]
    residual = measured - original
    result = {
        "wav_snr_db": snr(target, y), "si_sdr_db": si_sdr(target, y),
        "mag_snr_db": snr(abs(wanted), abs(measured)),
        "offroi_tf_preservation_db": db(energy(original[~edit_roi]), energy(residual[~edit_roi])),
        "peak_abs": float(np.abs(y).max()),
    }
    if case == "tone":
        result["tone_atten_db"] = db(tone_power(source-target), tone_power(y-target))
    if case == "noise":
        result["silence_noise_atten_db"] = db(energy(source[NOISE_ONLY]), energy(y[NOISE_ONLY]))
        result["active_snr_db"] = snr(target[~NOISE_ONLY], y[~NOISE_ONLY])
        result["clean_projection_gain_db"] = db(float(target @ y)**2, energy(target)**2)
    if case == "gap":
        result["gap_snr_db"] = snr(target[GAP_T], y[GAP_T])
        result["gap_level_db"] = db(energy(y[GAP_T]), energy(target[GAP_T]))
        result["outside_gap_snr_db"] = snr(source[~GAP_T], y[~GAP_T])
    if case == "chirp":
        result.update(ridge_metrics(y-source))
        result["chirp_delta_level_db"] = db(energy(residual[edit_roi]), energy((wanted-original)[edit_roi]))
    return result


def image_metrics(case, source_image, target_image, raw):
    base, orig_grid, _ = pixels(source_image)
    output, out_grid, colored_pct = pixels(raw)
    mask = roi(case)[::-1].repeat(2, axis=0).repeat(2, axis=1)
    difference = np.abs(output - base)
    original_mag = amplitudes(orig_grid)
    _, target_grid, _ = pixels(target_image)
    target_mag, out_mag = amplitudes(target_grid), amplitudes(out_grid)
    return out_grid, {
        "offroi_gray_changed_gt2_pct": float(100*np.mean(difference[~mask] > 2)),
        "offroi_gray_mae": float(difference[~mask].mean()),
        "offroi_active_gray_mae": float(difference[(~mask) & (base >= 80)].mean()),
        "offroi_mag_preservation_db": snr(original_mag[~roi(case)], out_mag[~roi(case)]),
        "raw_mag_snr_db": snr(target_mag, out_mag),
        "color_pixel_pct": colored_pct,
    }


def summary(rows):
    groups = {}
    for row in rows:
        key = (row["task"], row["method"])
        groups.setdefault(key, []).append(row)
    out = []
    for (task, method), samples in groups.items():
        stats = {}
        for field in sorted(set().union(*(row.keys() for row in samples)) - {"repeat"}):
            values = [row[field] for row in samples if isinstance(row.get(field), (float, int))]
            if values:
                stats[field] = {"median": float(np.median(values)), "min": min(values), "max": max(values), "n": len(values)}
        out.append({"task": task, "method": method, "n": len(samples), "metrics": stats})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", default="nb3_20261210")
    args = parser.parse_args()
    folder = RESULTS / args.capture
    wave_dir = folder / "audio"
    wave_dir.mkdir(parents=True, exist_ok=True)
    cases = fixtures()
    rows, rejected = [], []
    jpeg_file = next(iter(sorted(folder.glob("*_free_*.jpg"))), None)
    jpeg_settings = None
    if jpeg_file:
        with Image.open(jpeg_file) as jpeg:
            jpeg_settings = {"qtables": jpeg.quantization, "subsampling": JpegImagePlugin.get_sampling(jpeg)}

    def save(task, method, repeat, waveform, extra=None):
        fixture = CASES[task]
        compare = "copy" if task == "copy" else fixture
        source, target = cases[fixture]
        if task == "copy":
            target = source
        stem = f"{task}_{method}_{repeat:02d}"
        write_wav(wave_dir / f"{stem}.wav", waveform)
        rows.append({"task": task, "method": method, "repeat": repeat, "audio": f"audio/{stem}.wav",
                     **evaluate_audio(compare, source, target, waveform), **(extra or {})})

    for task, case in CASES.items():
        source, target = cases[case]
        compare = "copy" if task == "copy" else case
        source_z = stft(source)
        original_phase = np.exp(1j*np.angle(source_z))
        label = "input" if task == "copy" else "target"
        with Image.open(FIXTURES / f"{case}_input.png") as source_image, Image.open(FIXTURES / f"{case}_{label}.png") as target_image:
            _, grid, _ = pixels(source_image)
            save(task, "input", 0, source)
            save(task, "traditional", 0, traditional(compare, source))
            if task == "noise":
                save(task, "traditional_matched", 0, spectral_subtraction(source, oversubtraction=5.27, power_floor=0.0001))
            save(task, "png_roundtrip", 0, istft(np.vstack([amplitudes(grid), abs(source_z[-1:])]) * original_phase))
            if jpeg_settings and task == "copy":
                jpeg_buffer = io.BytesIO()
                source_image.save(jpeg_buffer, "JPEG", **jpeg_settings)
                with Image.open(jpeg_buffer) as local_jpeg:
                    jpeg_grid, jpeg_scores = image_metrics(task, source_image, target_image, local_jpeg)
                y = istft(np.vstack([amplitudes(jpeg_grid), abs(source_z[-1:])]) * original_phase)
                save(task, "jpeg_roundtrip", 0, y, jpeg_scores)
            if task == "copy":
                save(task, "png_griffinlim", 0, griffin_lim(np.vstack([amplitudes(grid), abs(source_z[-1:])])))
            if task in ("gap", "chirp"):
                _, target_grid, _ = pixels(target_image)
                save(task, "target_png_same_decoder", 0, reconstruct(source_z, amplitudes(target_grid), case, True))

    for path in sorted(folder.glob("*.json")):
        if path.name in {"summary.json", "rejected.json"}:
            continue
        attempt = json.loads(path.read_text(encoding="utf-8"))
        if "image" not in attempt:
            rejected.append({"file": path.name, "reason": attempt.get("error", "no image")})
            continue
        task, case, repeat, mode = (attempt[k] for k in ("task", "fixture", "repeat", "mode"))
        for item in attempt["inputs"]:
            fixture_path = FIXTURES / item["file"]
            if sha256(fixture_path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Input SHA-256 mismatch for {fixture_path} in {path.name}")
        image_path = folder / attempt["image"]
        if sha256(image_path.read_bytes()).hexdigest() != attempt["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {image_path}")
        source_z = stft(cases[case][0])
        label = "input" if task == "copy" else "target"
        with Image.open(image_path) as image, Image.open(FIXTURES / f"{case}_input.png") as base, Image.open(FIXTURES / f"{case}_{label}.png") as target:
            try:
                grid, image_scores = image_metrics(task, base, target, image)
            except ValueError as error:
                rejected.append({"file": path.name, "reason": str(error)})
                continue
        mag = amplitudes(grid)
        save(task, f"nb3_{mode}", repeat, reconstruct(source_z, mag, task, patch=False), image_scores)
        if task in ("tone", "gap", "chirp"):
            save(task, f"nb3_{mode}_local", repeat, reconstruct(source_z, mag, task, patch=True))

    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (folder / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (folder / "summary.json").write_text(json.dumps(summary(rows), indent=2), encoding="utf-8")
    (folder / "rejected.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
    print(f"{len(rows)} scored audio files; {len(rejected)} API captures unavailable for scoring")


if __name__ == "__main__":
    main()
