"""Ground-truth-assisted global shift probe. It never replaces the primary scores."""

import csv
import itertools
import json

import numpy as np
from scipy import ndimage

from prepare import FIXTURES, istft, stft
from score import MASKS, RESULTS, ap, domains, finalize_mask, si_sdr, wave


def main():
    table = json.loads((RESULTS/"metrics.json").read_text(encoding="utf-8"))["rows"]
    rows = []
    shifts = list(itertools.product(range(-2,3),range(-3,4)))
    for track in ("T1","T2","T3"):
        vocals = wave(FIXTURES/f"{track}_vocals.wav")
        V = stft(vocals)
        A,Y,X = (stft(wave(FIXTURES/f"{track}_{kind}.wav")) for kind in ("accomp","demucs","mix"))
        demucs_score = si_sdr(vocals,istft(Y))
        voice,other = domains(V,A)
        protected,leak = domains(V,A,Y)
        for row in [r for r in table if r["track"]==track and r["condition"] in "ABCD" and r.get("raw_image") and r["status"]=="ok"]:
            cond,rep = row["condition"],row["repeat"]
            good,bad = (leak,protected) if cond=="D" else (voice,other)
            core = np.s_[2:-2,3:-3]
            good,bad = good[core],bad[core]
            eligible = good | bad
            positives = good[eligible]
            with np.load(MASKS/f"{track}_{cond}_{rep}.npz") as blob:
                raw = blob["raw"]
            local = ap(raw[core][eligible],positives)
            candidates = []
            for df,dt in shifts:
                shifted = raw[2-df:raw.shape[0]-2-df,3-dt:raw.shape[1]-3-dt]
                value = ap(shifted[eligible],positives)
                candidates.append((value,df,dt))
            best,df,dt = max(candidates,key=lambda item:(item[0],-abs(item[1])-abs(item[2])))
            translated = ndimage.shift(raw,(df,dt),order=0,mode="constant",cval=0)
            shifted_score = si_sdr(vocals,istft(finalize_mask(translated,cond)*(Y if cond=="D" else X)))
            rows.append({"track":track,"condition":cond,"repeat":rep,"ap_unshifted":local,
                         "ap_best_small_shift":best,"delta_ap":best-local,"frequency_bins":df,"time_frames":dt,
                         "frequency_hz":df*15.625,"time_ms":dt*10,
                         "shifted_si_sdr_db":shifted_score,"si_sdr_change_after_shift_db":shifted_score-row["si_sdr_db"],
                         "shifted_si_sdr_vs_demucs_db":shifted_score-demucs_score})
    with (RESULTS/"geometry_diagnostic.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for condition in "ABCD":
        selected=[r for r in rows if r["condition"]==condition]
        gains=[r["delta_ap"] for r in selected]
        changes=[r["si_sdr_change_after_shift_db"] for r in selected]
        print(condition,"AP gain median/max",float(np.median(gains)),max(gains),
              "SI-SDR change median/min/max",float(np.median(changes)),min(changes),max(changes),
              "better than Demucs",sum(r["shifted_si_sdr_vs_demucs_db"]>0 for r in selected))


if __name__=="__main__":
    main()
