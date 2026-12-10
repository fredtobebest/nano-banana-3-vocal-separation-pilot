"""Create both per-repeat spectrogram figures, a mask figure, and a local blind listening page."""

from concurrent.futures import ThreadPoolExecutor
import csv
from html import escape
import json
import random
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from prepare import BINS, FIXTURES, FLOOR, FREQ, RATE, ROOT, TIME, dbfs, stft
from score import MASKS, RESULTS, domains, wave


TRACKS = ("T1", "T2", "T3")
SPECTROGRAMS = (("input","Mixture"),("truth","True vocals"),("baseline","Demucs"),
                ("A","A · mixture only"),("B","B · voice example"),
                ("C","C · paired example"),("D","D · Demucs cleanup"))
LABELS = {"input":"输入混合", "truth":"独立人声真值", "accomp":"独立伴奏真值", "baseline":"Demucs 基线",
          "A":"A 仅混合图", "B":"B 人声参照", "C":"C 混合与独立人声配对示例",
          "D":"D Demucs 加 NB3 标记", "gentle_D":"D 同一掩膜，最多衰减 3 dB",
          "oracle_D":"D 真值辅助诊断", "oracle_ratio":"原始混合加真值比例掩膜",
          "oracle_phase_sensitive":"真值相位敏感掩膜", "oracle_magnitude":"真值幅度与混合相位",
          "uniform_D":"Demucs 全局等能量降增益"}


def plot_spectrograms(index, repeat):
    fig, axes = plt.subplots(3,7,figsize=(17.5,7.1),sharex=True,sharey=True,layout="constrained")
    fig.suptitle(f"Source separation pilot · reconstructed audio · API replicate {repeat}",fontsize=16)
    for i,track in enumerate(TRACKS):
        for j,(cond,title) in enumerate(SPECTROGRAMS):
            ax=axes[i,j]
            if i==0:
                ax.set_title(title,fontsize=10)
            if j==0:
                ax.set_ylabel(f"{track}\nFrequency (kHz)",fontsize=9)
            if i==2:
                ax.set_xlabel("Time (s)",fontsize=9)
            row=index.get((track,cond,repeat if cond in "ABCD" else 0))
            if row is None:
                ax.text(0.5,0.5,"Missing output",ha="center",va="center",transform=ax.transAxes)
                continue
            z=stft(wave(ROOT/row["wav"]))[:BINS]
            image=ax.imshow(dbfs(z),origin="lower",aspect="auto",interpolation="nearest",
                            extent=(-0.005,TIME[-1]+0.005,-FREQ[1]/2000,(FREQ[BINS-1]+FREQ[1]/2)/1000),
                            cmap="magma",vmin=FLOOR,vmax=0)
            ax.set_ylim(0,4)
            ax.set_xlim(0,TIME[-1])
            ax.set_xticks([0,2,4])
            ax.tick_params(labelsize=8)
    fig.colorbar(image,ax=axes,label="STFT magnitude (dBFS)",shrink=0.84,pad=0.014)
    filename="spectrogram_comparison.png" if repeat==1 else "spectrogram_comparison_repeat2.png"
    fig.savefig(RESULTS/filename,dpi=150)
    plt.close(fig)


def plot_masks():
    titles=["Voice-dominant truth","A1","A2","B1","B2","C1","C2","D leakage proxy","D1","D2"]
    fig,axes=plt.subplots(3,len(titles),figsize=(19.7,7.0),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Raw NB3 mask luminance · white selects voice (A/B/C) or removal (D)",fontsize=15)
    for i,track in enumerate(TRACKS):
        v,a,y=(stft(wave(FIXTURES/f"{track}_{kind}.wav")) for kind in ("vocals","accomp","demucs"))
        good,bad=domains(v,a)
        keep,leak=domains(v,a,y)
        base=np.where(good,1,np.where(bad,0,0.22))
        d=np.where(leak,1,np.where(keep,0,0.22))
        examples=[base]
        for condition in "ABCD":
            if condition=="D":
                examples.append(d)
            for repeat in (1,2):
                path=MASKS/f"{track}_{condition}_{repeat}.npz"
                if path.exists():
                    with np.load(path) as file:
                        examples.append(file["raw"])
                else:
                    examples.append(None)
        for j,(title,mask) in enumerate(zip(titles,examples)):
            ax=axes[i,j]
            if i==0:
                ax.set_title(title,fontsize=9)
            if j==0:
                ax.set_ylabel(f"{track}\nFrequency (kHz)",fontsize=9)
            if i==2:
                ax.set_xlabel("Time (s)",fontsize=8)
            if mask is None:
                ax.text(.5,.5,"Missing",ha="center",va="center",transform=ax.transAxes)
                continue
            image=ax.imshow(mask,origin="lower",aspect="auto",interpolation="nearest",
                            extent=(-.005,TIME[-1]+.005,-FREQ[1]/2000,(FREQ[BINS-1]+FREQ[1]/2)/1000),
                            cmap="gray",vmin=0,vmax=1)
            ax.set_xlim(0,TIME[-1])
            ax.set_ylim(0,4)
            ax.set_xticks([0,2,4])
            ax.tick_params(labelsize=7)
    fig.colorbar(image,ax=axes,label="Selection",shrink=.83,pad=.01)
    fig.savefig(RESULTS/"mask_comparison.png",dpi=150)
    plt.close(fig)


def loudness(path):
    proc=subprocess.run(["ffmpeg","-hide_banner","-nostats","-loglevel","info","-i",str(path),
                         "-af","loudnorm=I=-24:LRA=7:TP=-1:print_format=json","-f","null","-"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,encoding="utf-8",errors="replace",check=True)
    stats=json.loads(re.findall(r"\{\s*\"input_i\".*?\}",proc.stderr,flags=re.S)[-1])
    return float(stats["input_i"]),float(stats["input_tp"])


def prepare_audition(index):
    folder=RESULTS/"audition"
    folder.mkdir(exist_ok=True)
    rows=list(index.items())
    with ThreadPoolExecutor(max_workers=6) as pool:
        readings=list(pool.map(lambda pair:loudness(ROOT/pair[1]["wav"]), rows))
    targets={track:-24.0 for track in TRACKS}
    for ((track,_,_),_),(loud,peak) in zip(rows,readings):
        if np.isfinite(loud) and loud > -68 and np.isfinite(peak):
            targets[track]=min(targets[track],loud-peak-1.2)
    created={}
    loudness_rows=[]
    for ((track,cond,repeat),row),(loud,peak) in zip(rows,readings):
        y=wave(ROOT/row["wav"])
        valid=np.isfinite(loud) and loud > -68
        gain=min(targets[track]-loud,-1.15-peak) if valid else 0.0
        playback=y*10**(gain/20)
        if np.max(np.abs(playback))>1:
            raise RuntimeError("PCM16 conversion would clip")
        name=f"{track}_{cond}_{repeat}.wav"
        wavfile.write(folder/name,RATE,np.rint(playback*32767).astype(np.int16))
        created[(track,cond,repeat)]={"url":"audition/"+name,"valid":valid}
        loudness_rows.append({"track":track,"condition":cond,"repeat":repeat,"file":name, "valid":valid,
                              "before_lufs":loud if valid else None,"gain_db":gain,"target_lufs":targets[track]})
    with ThreadPoolExecutor(max_workers=6) as pool:
        measured=list(pool.map(lambda row:loudness(folder/row["file"]),loudness_rows))
    for row,(level,peak) in zip(loudness_rows,measured):
        row.update(after_lufs=level if np.isfinite(level) else None,after_dbtp=peak if np.isfinite(peak) else None)
    with (RESULTS/"audition_levels.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=list(loudness_rows[0])); writer.writeheader(); writer.writerows(loudness_rows)
    print("listen",len(created),"targets",targets,"max LUFS abs error", max(abs(r["after_lufs"]-r["target_lufs"]) for r in loudness_rows if r["valid"]),flush=True)
    return created, targets


def listening(index, auditions, targets):
    rng=random.Random(6102026)
    blind=[]
    picks={}
    def player(key):
        info=auditions.get(key)
        if info is None:
            return "<p>此项没有可评分的音频。</p>"
        url=escape(info["url"])
        suffix="" if info["valid"] else "<small>电平太低，保留原电平</small>"
        return f'<audio controls preload="none" src="{url}"></audio>{suffix}'
    def radio(pair, field, title):
        return f'<fieldset><legend>{title}</legend>'+"".join(
            f'<label><input type="radio" name="{pair}-{field}" value="{value}">{name}</label>'
            for value,name in (("X","X"),("Y","Y"),("tie","接近"),("skip","无法判断")))+"</fieldset>"
    def pair(pid,track,first,second):
        keys=[first,second]
        rng.shuffle(keys)
        picks[pid]={letter:{"condition":key[1],"repeat":key[2]} for letter,key in zip(("X","Y"),keys)}
        cards="".join(f'<div><h4>{letter}</h4>{player(key)}</div>' for letter,key in zip(("X","Y"),keys))
        return (f'<article class="pair"><h3>{pid} · {track}</h3><div class="pair-audio">{cards}</div>'
                f'{radio(pid,"voice","哪版人声更完整自然？")}{radio(pid,"bleed","哪版残留伴奏更少？")}'
                f'<label>备注 <input class="notes" id="{pid}-notes" placeholder="例如漏字、伴奏、毛边"></label></article>')
    for i,track in enumerate(TRACKS,1):
        for repeat in (1,2):
            blind.append(pair(f"P{(i-1)*2+repeat:02}",track,(track,"baseline",0),(track,"D",repeat)))
    exploratory=[]
    for i,track in enumerate(TRACKS,1):
        exploratory.extend((pair(f"Q{(i-1)*2+1:02}",track,(track,"A",1),(track,"B",1)),
                            pair(f"Q{(i-1)*2+2:02}",track,(track,"B",1),(track,"C",1))))
    overview=[]
    for track in TRACKS:
        items=[]
        for key,row in index.items():
            if key[0]!=track:
                continue
            cond,repeat=key[1:]
            title=LABELS[cond]+(f" · 第 {repeat} 次" if repeat else "")
            mask=f' · <a href="../{escape(row["raw_image"])}">原始掩膜</a>' if row.get("raw_image") else ""
            items.append(f'<article><h3>{escape(title)}{mask}</h3>{player(key)}</article>')
        overview.append(f'<section><h3>{track} · {targets[track]:.1f} LUFS</h3><div class="pair-grid">{"".join(items)}</div></section>')
    answers="".join(f'<li>{pid} · '+" / ".join(f'{letter}＝{LABELS[k["condition"]]}'+(f' #{k["repeat"]}' if k['repeat'] else '') for letter,k in answer.items())+'</li>' for pid,answer in picks.items())
    html=f'''<!DOCTYPE html>
<html lang="zh-Hans"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NB3 音源分离盲听</title>
<style>
body{{max-width:1100px;padding:0 24px 60px;margin:32px auto;background:#f3f5f8;color:#152431;font:16px/1.55 system-ui,sans-serif}}
h1{{font-size:clamp(1.6rem,5vw,2.7rem);margin:0}} h2{{margin-top:1.8rem}} h3{{margin:0 0 12px}} h4{{margin:0 0 4px}} a{{color:#174db2}}
.pair-grid,.pair-audio{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:.9rem}}
.pair-grid:has(.pair){{grid-template-columns:repeat(auto-fit,minmax(min(100%,435px),1fr));}}
article{{background:white;border:1px solid #d4dde8;border-radius:12px;padding:14px}} audio{{width:100%;min-width:0}}
fieldset{{border:1px solid #cad7e6;border-radius:8px;margin:10px 0;padding:6px 10px}} label{{display:inline-block;margin:0 8px 5px 0}}
details{{margin:1rem 0}} summary{{cursor:pointer;font-weight:650;margin:8px 0}} img{{max-width:100%}} input.notes,input[type=text]{{max-width:85%}}
button{{background:#133d80;color:#fff;border:0;border-radius:7px;padding:.7rem 1rem;cursor:pointer;font:inherit}}
</style></head><body><h1>NB3 音源分离盲听</h1>
<p>先听 P01–P06。每组先听完 X、Y，再分别判断人声是否完整、残留伴奏多少。请用同一音量和设备。每个片段 5.11 秒，同曲各版按积分响度匹配。</p>
<p>可以直接回复各组的选择，也可以导出本地 JSON。听不出时选“接近”或“无法判断”。判断前保持答案和全量结果折叠。</p>
<p><a href="../../README.md">实验报告</a> · <a href="audition_levels.csv">试听响度记录</a></p>
<h2>主对照 · 6 组</h2><div class="pair-grid">{''.join(blind)}</div>
<details><summary>选听 · 参照图条件的 6 组对照</summary><p>只用于主观补充，第 1 次固定入选。两次完整输出可在下方听到。</p><div class="pair-grid">{''.join(exploratory)}</div></details>
<p><button id="export" type="button">导出试听记录 JSON</button> <span id="message" role="status"></span></p>
<details><summary>展开 X / Y 对照答案</summary><ul>{answers}</ul></details>
<details><summary>展开全部音频与原始掩膜</summary>{''.join(overview)}</details>
<details><summary>展开频谱对照图</summary><p><a href="spectrogram_comparison_repeat2.png">第 2 次的频谱</a> · <a href="mask_comparison.png">两次掩膜对照</a></p>
<img src="spectrogram_comparison.png" alt="第一轮的混合、独立人声、Demucs 与 NB3 重算频谱"></details>
<script>
const pairIds={json.dumps(list(picks))};
document.getElementById('export').addEventListener('click',()=>{{
 const form=pairIds.map(id=>({{id, voice:document.querySelector(`[name="${{id}}-voice"]:checked`)?.value||null,
   bleed:document.querySelector(`[name="${{id}}-bleed"]:checked`)?.value||null,
   notes:document.getElementById(`${{id}}-notes`).value}}));
 const url=URL.createObjectURL(new Blob([JSON.stringify({{created:new Date().toISOString(),responses:form}},null,2)],{{type:'application/json'}}));
 const a=document.createElement('a');a.href=url;a.download='nb3-separation-listening.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 document.getElementById('message').textContent='已生成本地记录。';
}});
</script></body></html>'''
    (RESULTS/"listen.html").write_text(html,encoding="utf-8")
    (RESULTS/"blind_key.json").write_text(json.dumps(picks,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    rows=json.loads((RESULTS/"metrics.json").read_text(encoding="utf-8"))["rows"]
    index={(r["track"],r["condition"],r["repeat"]):r for r in rows if r.get("wav")}
    for track in TRACKS:
        for cond,file in (("truth","vocals"),("accomp","accomp")):
            index[(track,cond,0)]={"wav":(FIXTURES/f"{track}_{file}.wav").relative_to(ROOT).as_posix()}
    plot_spectrograms(index,1);plot_spectrograms(index,2);plot_masks()
    auditions,targets=prepare_audition(index)
    listening(index,auditions,targets)


if __name__=="__main__":
    main()
