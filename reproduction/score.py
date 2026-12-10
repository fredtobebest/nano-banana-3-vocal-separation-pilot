"""Apply fixed masks, score alignment and source separation, and archive every trial."""

import csv
import hashlib
import json

import numpy as np
from PIL import Image
from scipy import fft, ndimage
from scipy.io import wavfile

from collect import CAPTURE, plan, stem_for
from prepare import BINS, FIXTURES, MODEL_RATE, N, N_NATIVE, RATE, ROOT, SOURCES, decode, istft, resample, stft, wav


RESULTS = ROOT / "results"
WAVES = RESULTS / "audio"
MASKS = RESULTS / "masks"
EPS = 1e-18
MIN_STFT = 0.5*10**(-55/20)
SMOOTH_SIGMA = 0.65
MAX_D_REDUCTION_DB = 12.0


def wave(path):
    fs, x = wavfile.read(path)
    if fs != RATE or x.shape != (N,) or not np.isfinite(x).all():
        raise ValueError(f"unexpected waveform shape or rate: {path}")
    return np.asarray(x, dtype=float)


def power(x):
    return float(np.sum(abs(x)**2))


def db(a,b):
    return float(10*np.log10((a+EPS)/(b+EPS)))


def si_sdr(target, y):
    s, estimate = target-target.mean(), y-y.mean()
    target_proj = s*(s @ estimate / (s @ s + EPS))
    return db(power(target_proj), power(estimate-target_proj))


def pitch_track(y):
    """YIN-style first trough of cumulative-mean normalized difference on 64 ms windows."""
    size = 1024
    first, last = int(RATE/600), int(RATE/70)
    reading = np.pad(y, (size//2,size//2))
    frames = np.lib.stride_tricks.sliding_window_view(reading, size)[::160][:512]
    frames = frames - frames.mean(axis=1, keepdims=True)
    reference_len = size-last
    prefix = frames[:, :reference_len]
    length = fft.next_fast_len(2*size)
    correlate = fft.irfft(fft.rfft(frames,n=length) * np.conj(fft.rfft(prefix,n=length)),n=length)[:, :last+1]
    cum = np.pad(np.cumsum(frames**2,axis=1),((0,0),(1,0)))
    d = np.maximum(0, cum[:,reference_len:reference_len+last+1]-cum[:,:last+1]+cum[:,[reference_len]]-2*correlate)
    d[:, 1:] *= np.arange(1,last+1)/np.maximum(np.cumsum(d[:,1:],axis=1),EPS)
    d[:,0] = 1.0
    minima = (d[:,first:last] <= d[:,first-1:last-1]) & (d[:,first:last] < d[:,first+1:last+1])
    minima &= d[:,first:last] < 0.18
    k = np.argmax(minima,axis=1)+first
    center = np.arange(len(frames))
    lo, mid, hi = d[center,k-1], d[center,k], d[center,k+1]
    delta = np.clip(0.5*(lo-hi)/np.maximum(lo-2*mid+hi, EPS),-0.5,0.5)
    rms = np.sqrt(np.mean(frames**2,axis=1))
    valid = minima.any(axis=1) & (rms >= max(0.0002, 0.045*float(np.max(rms))))
    return np.where(valid,RATE/(k+delta), np.nan)


def pitch_scores(pitch_reference,y):
    p = pitch_track(y)
    ref_valid = np.isfinite(pitch_reference)
    both = ref_valid & np.isfinite(p)
    errors = 1200*np.abs(np.log2(p[both]/pitch_reference[both]))
    n = np.count_nonzero(ref_valid)
    return {"f0_ref_frames":int(n), "f0_est_frames":int(np.isfinite(p).sum()),
            "f0_coverage_pct":float(100*both.sum()/n) if n else None,
            "f0_within_50c_pct":float(100*(errors<=50).sum()/n) if n else None,
            "f0_cents_med_detected":float(np.median(errors)) if len(errors) else None}


def ap(scores,labels):
    labels = np.asarray(labels,dtype=bool)
    positives = labels.sum()
    if positives == 0:
        return None
    order = np.argsort(-scores,kind="stable")
    ordered = scores[order]
    hits = np.cumsum(labels[order])
    breaks = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]),len(scores)-1]
    return float(np.sum(np.diff(np.r_[0,hits[breaks]])*hits[breaks]/(breaks+1))/positives)


def domains(v,a,d=None):
    v, a = np.abs(v[:BINS]), np.abs(a[:BINS])
    valid = np.maximum(v,a)>=MIN_STFT
    if d is not None:
        valid &= np.abs(d[:BINS]) >= MIN_STFT
    return valid & (v>=np.sqrt(2)*a), valid & (a>=np.sqrt(2)*v)


def salience(raw,good,bad,input_spec):
    chosen = raw >= 0.5
    valid = good | bad
    positive = good[valid]
    magnitude = abs(input_spec[:BINS])
    chosen_active = chosen & (magnitude>=MIN_STFT)
    result = {"mask_AP":ap(raw[valid],positive), "mask_AP_chance":float(positive.mean()),
              "mask_AP_input_magnitude":ap(magnitude[valid],positive),
              "mask_mean":float(raw.mean()), "mask_all_ge_half_pct":float(100*chosen.mean()),
              "mask_active_ge_half_pct":float(100*chosen_active.sum()/max(1,(abs(input_spec[:BINS])>=MIN_STFT).sum())),
              "mask_ge_half_precision":float((chosen&good).sum()/max(1,(chosen&valid).sum())),
              "mask_ge_half_recall":float((chosen&good).sum()/max(1,good.sum())),
              "mask_energy_weighted_good_mean":float(np.average(raw[good],weights=abs(input_spec[:BINS][good])**2)),
              "mask_energy_weighted_bad_mean":float(np.average(raw[bad],weights=abs(input_spec[:BINS][bad])**2)),
              "mask_marked_pixels_outside_signal_pct":float(100*(chosen & ~chosen_active).sum()/max(1,chosen.sum()))}
    return result


def read_mask(path):
    with Image.open(path) as image:
        if image.size != (1024,1024):
            raise ValueError(f"wrong raster dimensions {image.size}")
        rgba = image.convert("RGBA")
        if rgba.getchannel("A").getextrema() != (255,255):
            raise ValueError("mask is not fully opaque")
        rgb = np.asarray(rgba.convert("RGB"))
        gray = np.asarray(rgba.convert("L"),dtype=float)
    raw = gray.reshape(BINS,2,BINS,2).mean(axis=(1,3))[::-1]/255
    return raw, {"non_gray_px_pct":float(100*np.mean(np.ptp(rgb,axis=2)>3)),
                 "gray_sd":float(raw.std()),"gray_exact_black_pct":float(100*np.mean(gray==0))}


def finalize_mask(raw, condition):
    smooth = ndimage.gaussian_filter(raw, SMOOTH_SIGMA, mode="nearest")
    gain = 10**(-MAX_D_REDUCTION_DB*smooth/20) if condition == "D" else smooth
    return np.vstack([gain,gain[-1:]])


def score_wave(y, v, a, f0_reference):
    pairs = np.column_stack([v,a])
    fit, *_ = np.linalg.lstsq(pairs,y,rcond=None)
    matched_v, matched_a = fit[0]*v, fit[1]*a
    return {"si_sdr_db":si_sdr(v,y), "wav_snr_db":db(power(v),power(v-y)),
            "vocal_projection_gain_db":db(power(matched_v),power(v)),
            "vocal_projection_signed_scale":float(fit[0]),
            "accomp_projection_gain_db":db(power(matched_a),power(a)),
            "projection_sir_db":db(power(matched_v),power(matched_a)),
            "projection_leftover_rms":float(np.sqrt(np.mean((y-matched_v-matched_a)**2))),
            **pitch_scores(f0_reference,y)}


def main():
    WAVES.mkdir(parents=True, exist_ok=True)
    MASKS.mkdir(exist_ok=True)
    rows, trajectories = [], {}
    fixtures = {r["id"]:r for r in json.loads((FIXTURES/"manifest.json").read_text(encoding="utf8"))}
    api_summary = {"attempts":0,"recognizable_masks":0,"allowed_budget_usd":2.0,"estimated_usd":0.0,"unknown_cost_attempts":0}

    for track in ("T1","T2","T3"):
        x, v, a, dem = (wave(FIXTURES/f"{track}_{kind}.wav") for kind in ("mix","vocals","accomp","demucs"))
        X, V, A, Y = (stft(w) for w in (x,v,a,dem))
        good, bad = domains(V,A)
        vdom, adom = domains(V,A,Y)
        track_meta = fixtures[track]
        lead_full = decode(SOURCES/track_meta["voice_stems"][0]["name"])
        start = round(track_meta["start_s"]*MODEL_RATE)
        lead = resample(lead_full[start:start+N_NATIVE])
        f0_reference = pitch_track(lead)
        trajectories[track] = {"median_hz":float(np.nanmedian(f0_reference)), "p10_hz":float(np.nanpercentile(f0_reference,10)),
                                "p90_hz":float(np.nanpercentile(f0_reference,90)), "frames":int(np.isfinite(f0_reference).sum())}
        dem_scores = score_wave(dem,v,a,f0_reference)

        def save(label, repeat, y, gain=None, extra=None, apply_to="mix"):
            path = WAVES/f"{track}_{label}_{repeat}.wav"
            wav(path,RATE,y)
            row = {"track":track,"condition":label,"repeat":repeat,"status":"ok","wav":path.relative_to(ROOT).as_posix(),
                   **score_wave(y,v,a,f0_reference), **(extra or {})}
            if gain is not None and apply_to == "mix":
                rv, ra = istft(gain*V), istft(gain*A)
                row.update(exact_vocal_energy_change_db=db(power(rv),power(v)),
                           exact_accomp_energy_change_db=db(power(ra),power(a)),
                           exact_vocal_only_snr_db=db(power(v),power(v-rv)),
                           exact_component_sir_db=db(power(rv),power(ra)),
                           additive_roundoff_db=db(power(y),power(y-rv-ra)))
            if apply_to == "demucs":
                after = stft(y)[:BINS]
                row.update(d_delta_si_sdr_db=row["si_sdr_db"]-dem_scores["si_sdr_db"],
                           d_delta_wav_snr_db=row["wav_snr_db"]-dem_scores["wav_snr_db"],
                           d_voice_dominant_change_db=db(power(after[vdom]),power(Y[:BINS][vdom])),
                           d_accomp_dominant_change_db=db(power(after[adom]),power(Y[:BINS][adom])),
                           d_removed_component_si_sdr_db=si_sdr(a,dem-y))
            rows.append(row)

        save("input",0,x,np.ones_like(X,dtype=float))
        save("baseline",0,dem,apply_to="demucs")
        ideal = abs(V)**2/np.maximum(abs(V)**2+abs(A)**2,EPS)
        save("oracle_ratio",0,istft(ideal*X),ideal)
        real_oracle = np.clip(np.real(V*np.conj(X))/np.maximum(abs(X)**2,EPS),0,1)
        save("oracle_phase_sensitive",0,istft(real_oracle*X),real_oracle)
        save("oracle_magnitude",0,istft(abs(V)*np.exp(1j*np.angle(X))))
        dem_oracle = np.clip(np.real(V*np.conj(Y))/np.maximum(abs(Y)**2,EPS),10**(-MAX_D_REDUCTION_DB/20),1)
        save("oracle_D",0,istft(dem_oracle*Y),dem_oracle,apply_to="demucs")

        for job in [job for job in plan() if job[0]==track]:
            _, condition, repeat = job
            stem = stem_for(job)
            meta_path = CAPTURE/f"{stem}.json"
            error_row = {"track":track,"condition":condition,"repeat":repeat,"status":"no_output"}
            if not meta_path.is_file():
                rows.append({**error_row,"error":"No request record"})
                continue
            api_summary["attempts"] += 1
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            api_summary["unknown_cost_attempts"] += int("estimated_usd" not in meta)
            api_summary["estimated_usd"] += meta.get("estimated_usd",0)
            extra = {"api_seconds":meta.get("seconds"), "api_usd":meta.get("estimated_usd"), "api_http":meta.get("http_status"),
                     "api_record":meta_path.relative_to(ROOT).as_posix(), "api_image_count":len(meta.get("images",[]))}
            for item in meta["inputs"]:
                p = FIXTURES/item["path"]
                if hashlib.sha256(p.read_bytes()).hexdigest()!=item["sha256"]:
                    raise ValueError(f"input hash mismatch in {meta_path}: {item['path']}")
            if len(meta.get("images",[])) != 1:
                rows.append({**error_row,**extra,"error":meta.get("error","Expected exactly one returned image")})
                continue
            image = meta["images"][0]
            path = CAPTURE/image["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=image["sha256"]:
                raise ValueError(f"output hash mismatch in {meta_path}")
            extra.update(raw_image=path.relative_to(ROOT).as_posix())
            try:
                raw, raster_metrics = read_mask(path)
            except (OSError,ValueError) as error:
                rows.append({**error_row,**extra,"error":str(error)})
                continue
            api_summary["recognizable_masks"] += 1
            expected, avoid, input_spec = (adom,vdom,Y) if condition=="D" else (good,bad,X)
            gain = finalize_mask(raw,condition)
            y = istft(gain*input_spec)
            np.savez_compressed(MASKS/f"{stem}.npz", raw=raw.astype(np.float32), gain=gain.astype(np.float32))
            direct_gain = np.vstack([raw,raw[-1:]])
            if condition=="D":
                direct_gain = 10**(-MAX_D_REDUCTION_DB*direct_gain/20)
            direct = istft(direct_gain*input_spec)
            extra.update({**salience(raw,expected,avoid,input_spec),**raster_metrics,
                          "local_smoothing_delta_si_sdr_db":si_sdr(v,y)-si_sdr(v,direct)})
            save(condition,repeat,y,gain,extra,apply_to="demucs" if condition=="D" else "mix")
            if condition=="D":
                # Uniform-gain control matches the corresponding D trial's total output energy.
                scale = np.sqrt(power(y)/max(power(dem),EPS))
                save("uniform_D",repeat,dem*scale,apply_to="demucs")
                # Offline sensitivity analysis using the same selection with a gentler 3 dB cap.
                save("gentle_D",repeat,istft(gain**0.25*Y),apply_to="demucs")

    rows.sort(key=lambda r:(r["track"],r["condition"],r["repeat"]))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (RESULTS/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    stats = {"api":api_summary,"pitch_reference":trajectories,"rows":rows}
    (RESULTS/"metrics.json").write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf-8")
    print(len(rows), api_summary, trajectories, flush=True)


if __name__ == "__main__":
    main()
