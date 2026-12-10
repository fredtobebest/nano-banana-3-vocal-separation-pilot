"""Render waveform scores, spectrograms, and an offline listening page."""

import argparse
import csv
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from protocol import CASES, FRAMES, FREQ, RESULTS, stft


LABELS = {
    "copy": ("无操作复制", "Copy control", 2.4),
    "tone": ("移除 1406.25 Hz 固定音", "Tone removal", 2.4),
    "noise": ("去除白噪声", "White-noise reduction", 2.8),
    "gap": ("填补 200 ms 缺口", "200 ms gap repair", 2.0),
    "chirp": ("添加两个扫频", "Add two sweeps", 3.7),
}
METHODS = {
    "input": ("输入", "Input"),
    "target": ("参考真值", "Reference"),
    "traditional": ("传统 DSP", "Traditional DSP"),
    "traditional_matched": ("传统谱减 · 匹配静音段衰减", "Noise-matched spectral subtraction"),
    "nb3_free": ("NB3 自由编辑 · JPEG", "NB3 free / JPEG"),
    "nb3_mask": ("NB3 API 掩膜 · JPEG", "NB3 mask / JPEG"),
    "nb3_png": ("NB3 自由编辑 · PNG", "NB3 free / PNG"),
    "nb3_free_local": ("自由 JPEG + 本地约束", "JPEG + local constraint"),
    "nb3_mask_local": ("API 掩膜 JPEG + 本地约束", "Mask + local constraint"),
    "nb3_png_local": ("自由 PNG + 本地约束", "PNG + local constraint"),
    "png_roundtrip": ("原 PNG 往返 · 保留相位", "Unedited PNG + source phase"),
    "jpeg_roundtrip": ("本地 JPEG 往返 · 保留相位", "Local JPEG + source phase"),
    "png_griffinlim": ("原 PNG 往返 · Griffin–Lim", "Unedited PNG + Griffin–Lim"),
    "target_png_same_decoder": ("真值 PNG + 同一局部解码器", "Target PNG + same decoder"),
}


def target_path(folder, task):
    label = "input" if task == "copy" else "target"
    return folder.parent / "fixtures" / f"{CASES[task]}_{label}.wav"


def figure(folder, rows):
    methods = ["input", "target", "traditional", "nb3_free", "nb3_mask", "nb3_png"]
    fig, axes = plt.subplots(5, 6, figsize=(15.5, 10.2), layout="constrained", sharex=True)
    fig.suptitle("Nano Banana 3 spectrogram editing · reconstructed audio · API replicate 02", fontsize=17)
    image = None
    index = {(row["task"], row["method"], int(row["repeat"])): row for row in rows}
    for row_index, (task, (_, name, max_khz)) in enumerate(LABELS.items()):
        for column, method in enumerate(methods):
            ax = axes[row_index, column]
            if row_index == 0:
                ax.set_title(METHODS[method][1], fontsize=10)
            if column == 0:
                ax.set_ylabel(f"{name}\nkHz", fontsize=9)
            else:
                ax.tick_params(labelleft=False)
            if row_index == len(LABELS)-1:
                ax.set_xlabel("Time (s)", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.set_ylim(0, max_khz)
            ax.set_xlim(0, FRAMES[-1])
            number = 2 if method.startswith("nb3") else 0
            key = "traditional_matched" if task == "noise" and method == "traditional" else method
            row = index.get((task, key, number))
            if method == "target":
                audio = target_path(folder, task)
            elif row:
                audio = folder / row["audio"]
            else:
                ax.set_facecolor("#f0f0f0")
                note = "No API mask trial" if method == "nb3_mask" and task in ("copy", "noise") else "Replicate unavailable"
                ax.text(0.5, 0.5, note, ha="center", va="center", transform=ax.transAxes, fontsize=8)
                continue
            _, y = wavfile.read(audio)
            dbfs = 20*np.log10(np.maximum(2*abs(stft(y)), 1e-4))
            image = ax.imshow(dbfs, origin="lower", aspect="auto", interpolation="nearest", vmin=-80, vmax=0,
                              extent=(-0.002, FRAMES[-1]+0.002, -FREQ[1]/2000, (FREQ[-1]+FREQ[1]/2)/1000), cmap="magma")
    fig.colorbar(image, ax=axes, shrink=0.76, label="STFT magnitude (dBFS)", pad=0.018)
    fig.savefig(folder / "spectrogram_comparison.png", dpi=150)
    plt.close(fig)


def control_figure(folder, rows):
    panels = [
        ("copy", "Copy the spectrum unchanged", [
            ("png_roundtrip", "Local PNG round trip"),
            ("jpeg_roundtrip", "Local JPEG round trip"),
            ("nb3_free", "NB3 · JPEG"),
            ("nb3_png", "NB3 · PNG"),
        ]),
        ("noise", "Remove white noise · about 31 dB attenuation in silent intervals", [
            ("input", "Noisy input"),
            ("traditional_matched", "Spectral subtraction"),
            ("nb3_free", "NB3 · JPEG"),
            ("nb3_png", "NB3 · PNG"),
        ]),
        ("tone", "Remove a steady tone · local edits preserve the spectrum outside the target region", [
            ("traditional", "Notch filter"),
            ("nb3_free", "NB3 · JPEG"),
            ("nb3_free_local", "NB3 · JPEG + local edit"),
            ("nb3_mask", "NB3 · masked JPEG"),
            ("nb3_mask_local", "NB3 · masked JPEG + local edit"),
            ("nb3_png", "NB3 · PNG"),
            ("nb3_png_local", "NB3 · PNG + local edit"),
        ]),
    ]
    grouped_scores = {}
    for row in rows:
        key = (row["task"], row["method"])
        grouped_scores.setdefault(key, []).append(float(row["wav_snr_db"]))

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.1), sharex=True, layout="constrained",
                             height_ratios=[len(panel[2]) for panel in panels])
    fig.suptitle("Nano Banana 3 spectrogram editing controls", fontsize=19, fontweight="bold", color="#172339")
    for ax, (task, title, methods) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10, color="#172339")
        ax.set_yticks(range(len(methods)), [label for _, label in methods], fontsize=10)
        ax.set_ylim(len(methods) - 0.5, -0.5)
        ax.tick_params(axis="both", length=0, colors="#334155", pad=6)
        ax.grid(axis="x", color="#e2e8f0")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for position, (method, _) in enumerate(methods):
            scores = grouped_scores.get((task, method), [])
            if not scores:
                continue
            color = "#147d64" if method.endswith("_local") else "#5455a6" if method.startswith("nb3_") else "#34465c"
            offsets = np.linspace(-0.23, 0.23, len(scores)) if len(scores) > 1 else [0]
            ax.scatter(scores, position + np.asarray(offsets), s=36, color=color,
                       edgecolor="white", linewidth=0.55, zorder=3)

    plotted_scores = [score for task, _, methods in panels for method, _ in methods
                      for score in grouped_scores.get((task, method), [])]
    axes[-1].set_xlim(min(0, min(plotted_scores)), max(50, max(plotted_scores) + 1))
    axes[-1].set_xlabel("Waveform SNR (dB) · higher is better · one point per result", fontsize=11, labelpad=8)
    fig.savefig(folder / "spectrogram_controls.png", dpi=165)
    plt.close(fig)


def make_pcm16(source, destination):
    rate, x = wavfile.read(source)
    if np.max(np.abs(x)) >= 1:
        raise ValueError(f"PCM16 listening version would clip: {source}")
    wavfile.write(destination, rate, np.rint(x*32767).astype(np.int16))


def listening_page(folder, rows):
    auditions = folder / "pcm16"
    auditions.mkdir(exist_ok=True)
    sections = []
    for task, (label, _, _) in LABELS.items():
        task_rows = [row for row in rows if row["task"] == task]
        filename = f"{task}_target.wav"
        make_pcm16(target_path(folder, task), auditions / filename)
        cards = [f'<article><h3>参考真值</h3><audio controls preload="none" src="pcm16/{filename}"></audio></article>']
        for method, (method_label, _) in METHODS.items():
            for row in (r for r in task_rows if r["method"] == method):
                path = Path(row["audio"])
                make_pcm16(folder / path, auditions / path.name)
                repeat = f"，第 {int(row['repeat'])} 次" if int(row["repeat"]) else ""
                snr = float(row["wav_snr_db"])
                measure = f"波形 SNR {snr:.1f} dB" if snr < 100 else "波形误差低于计算下限"
                cards.append(f'<article><h3>{escape(method_label+repeat)}</h3><p>{measure}</p>'
                             f'<audio controls preload="none" src="pcm16/{escape(path.name)}"></audio></article>')
        sections.append(f'<section id="{task}"><h2>{escape(label)}</h2><div class="cards">{"".join(cards)}</div></section>')
    nav = "".join(f'<a href="#{task}">{escape(labels[0])}</a>' for task, labels in LABELS.items())
    html = f'''<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nano Banana 3 频谱编辑试听</title><style>
body{{margin:2rem auto 4rem;padding:0 1.25rem;max-width:76rem;background:#f6f7f9;color:#142033;font:16px/1.5 system-ui,sans-serif}}
h1{{font-size:clamp(1.55rem,4vw,2.65rem);line-height:1.15}} h2{{margin-top:2.5rem}} h3{{font-size:1rem;margin:0 0 .45rem}}
p{{margin:.45rem 0 1rem}} a{{color:#154eba}} nav{{display:flex;gap:.7rem 1.3rem;flex-wrap:wrap;margin:1.2rem 0}}
img{{max-width:100%;height:auto}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:.7rem}}
article{{background:#fff;border:1px solid #d9e0e8;border-radius:10px;padding:.8rem}} article p{{color:#4a5a71;font-size:.87rem}}
audio{{width:100%;max-width:23rem}}
</style></head><body><h1>Nano Banana 3 频谱编辑试听</h1>
<p>音频约两秒，统一按原电平转为 PCM16。计算指标使用原始浮点波形。方法见 <a href="../../../../docs/spectrogram-controls.md#中文">实验附录</a>。</p>
<nav>{nav}</nav><details><summary>展开频谱对照图</summary><img src="spectrogram_comparison.png" alt="五项任务的输入、参考、传统 DSP 和 Nano Banana 3 输出频谱"></details>
{''.join(sections)}</body></html>'''
    (folder / "listen.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", default="nb3_20261210")
    args = parser.parse_args()
    folder = RESULTS / args.capture
    with (folder / "metrics.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    figure(folder, rows)
    control_figure(folder, rows)
    listening_page(folder, rows)


if __name__ == "__main__":
    main()
