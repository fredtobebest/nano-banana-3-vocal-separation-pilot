# Spectrogram editing controls · 频谱编辑基础验证 · スペクトログラム編集の基礎検証

[English](#english) · [中文](#中文) · [日本語](#日本語) · [Figure and data](#figure-and-data) · [Reproduce](#reproduce)

## English

**When the location of an unwanted tone is known, applying the edit only inside that region preserves the original spectrum elsewhere.** These checks used roughly two-second synthetic clips to measure what happens to audio during image editing. They informed the decision to apply masks to the original complex spectrum in the follow-up vocal separation pilot. [Vocal separation report](../README.md)

- **Copy the input.** A local JPEG round trip using the API output’s quantization tables and subsampling setting scored **48.15 dB** waveform SNR with the original phase. Asking NB3 to return the same image unchanged yielded **15.43–17.03 dB** across three JPEG outputs. One of three PNG outputs matched every RGB pixel. The other two scored 14.57 and 17.24 dB.
- **Match the noise reduction.** At about 31 dB of attenuation in the silent intervals of the white-noise clip, spectral subtraction scored **27.2 dB** whole-clip waveform SNR. The two NB3 free-edit groups had medians of **6.0 and 5.9 dB**, down from 11.3 dB in the noisy input. The strength of spectral subtraction was adjusted after measuring NB3’s attenuation.
- **Remove a steady tone.** Direct reconstruction from NB3’s edited images gave group medians of 14.3–23.7 dB waveform SNR. Keeping the original complex spectrum outside the known edit region lifted them to **28.1–30.4 dB**, close to the notch filter’s **30.7 dB**. The notch still suppressed the interference itself by about 35–37 dB more than the direct-reconstruction medians.

Each of the five tasks used one synthetic input. We made three independent requests per applicable configuration and scored **all 39 returned images**. The grayscale spectrograms were 1024×1024 pixels with amplitudes mapped from −80 to 0 dBFS. Free JPEG and free PNG used different API endpoints, so their comparison also includes endpoint effects. Median request time was 13.0 s and usage-based estimated cost totaled US$1.95. [Figure and data](#figure-and-data) · [Offline reproduction](#reproduce)

![Waveform SNR for three controls. Local JPEG copy scores 48.15 dB, while NB3 JPEG copies range from 15.43 to 17.03 dB. At matched noise attenuation spectral subtraction scores 27.2 dB, above both NB3 free-edit medians near 6 dB. In the steady-tone task, applying a known local edit region raises the group medians to 28.1–30.4 dB.](../figures/spectrogram-controls.png)

## 中文

**已知干扰音的位置时，只采纳图像在目标区域内的改动，可以保住区域外的原始频谱。** 这轮先导实验用约 2 秒的合成音频测量图像编辑本身的误差，为后来的人声分离实验提供了采用数值掩膜的依据。[人声分离报告](../README.zh.md)

- **原样返回。** 保留原相位并用 API JPEG 的量化表和采样设置进行本地往返，波形 SNR 为 **48.15 dB**。要求 NB3 原样返回同一图，三次 JPEG 结果为 **15.43–17.03 dB**。三次 PNG 里有一次逐 RGB 像素一致，另两次为 14.57 和 17.24 dB。单靠 JPEG 压缩解释不了这些变化。
- **等量降噪。** 同一白噪声样本的静音段都衰减约 31 dB 时，传统谱减的整段波形 SNR 为 **27.2 dB**，NB3 的两个自由编辑配置中位数分别为 **6.0 和 5.9 dB**。原始带噪音频为 11.3 dB。谱减强度是在看到 NB3 的衰减量后调整的，以便在同一个降噪量下比较原信号的保留程度。
- **去固定干扰音。** 直接解码 NB3 图像，各配置的整段 SNR 中位数为 14.3–23.7 dB。用已知目标区域做约束、保留区域外的原复谱后，升到 **28.1–30.4 dB**，接近陷波的 **30.7 dB**。陷波对目标频率的抑制仍比 NB3 直接解码各组的中位数多约 35–37 dB。

五项任务各用一个合成样本，每种适用配置独立生成三次，共 **39 次可评分输出**。频谱图统一用 1024×1024 灰度图和 −80 至 0 dBFS 的幅度映射。自由 JPEG 和自由 PNG 使用了不同 API 端点，结果反映整条处理链的差异。请求耗时中位数为 13.0 秒，按用量估算共约 1.95 美元。[对照图和全部指标](#figure-and-data) · [离线复现](#reproduce)

![波形 SNR 对照图，展示原样复制、等量降噪和去固定干扰音的逐次结果。](../figures/spectrogram-controls.zh.png)

## 日本語

**余計な音の位置が分かっているなら、画像の変更はその範囲に限って反映すると、範囲外のスペクトルを保てます。** 歌声分離に先立ち、約2秒の合成音を使って、スペクトログラムを画像として編集したときに波形がどれだけ変わるかを調べました。この結果を踏まえ、歌声分離では元の複素スペクトルにマスクをかけています。[歌声分離のレポート](../README.ja.md)

- **元画像の再出力。** API が返した JPEG と同じ量子化テーブルとサンプリング設定で画像を圧縮し、元の位相で波形に戻すと、SNR は **48.15 dB** でした。同じ画像をそのまま返すよう NB3 に指示した場合、JPEG の3試行は **15.43〜17.03 dB** でした。PNG で全画素の RGB 値が一致したのは3試行のうち1回で、残りは 14.57 dB と 17.24 dB でした。
- **ノイズ低減量をそろえた比較。** 無音区間の白色雑音を約 31 dB 抑えたとき、クリップ全体の波形 SNR はスペクトル減算で **27.2 dB**、NB3 の自由編集では中央値が **6.0 dB と 5.9 dB** でした。処理前は 11.3 dB です。スペクトル減算の強さは、NB3 の雑音低減量を測ったあとに調整しました。
- **一定周波数の妨害音を除去。** NB3 の画像をそのまま波形に戻すと、設定ごとの SNR の中央値は 14.3〜23.7 dB でした。編集範囲の外側に元の複素スペクトルを残すと、**28.1〜30.4 dB** に上がりました。ノッチフィルターでは **30.7 dB** で、妨害音自体も NB3 の各設定の中央値より約 35〜37 dB 強く抑えられました。

5課題とも合成音は1種類です。各設定で3回ずつ生成し、**計39件**を評価しました。スペクトログラムは 1024×1024 ピクセルのグレースケールで、−80〜0 dBFS の振幅を表します。自由編集の JPEG と PNG では API の接続先も異なります。応答時間の中央値は13.0秒、費用は利用量から見積もって約1.95米ドルでした。[比較図と測定データ](#figure-and-data) · [再現手順](#reproduce)

![元画像の再出力、雑音低減量をそろえた比較、一定周波数の妨害音除去について、試行ごとの波形 SNR を示す図。](../figures/spectrogram-controls.ja.png)

## Figure and data

Each dot is one scored reconstruction or DSP result. The full CSV includes every scored API output, alternate reconstructions from the same images, the DSP baselines, and the gap and chirp tests. `repeat` is the API trial index. Rows with `repeat=0` are local controls. The `audio` paths are relative to the generated capture directory.

- [Full metrics CSV](../data/spectrogram-controls.csv)
- [Frozen WAV and spectrogram inputs, original API images, and request records](../archives/spectrogram-controls-inputs.zip)
- [Related work: Spectrogram Audio Bench](https://github.com/ZaychikLiu/spectrogram-audio-bench) · [banana-audio](https://github.com/donovanquiche569-stack/banana-audio) · [Speech editing demo](https://github.com/jokiatgithub/nano-banana-3-audio-editing)

## Reproduce

Use Python with NumPy, SciPy, Pillow, and Matplotlib. The archived inputs preserve the exact PNG bytes used for the API requests. The scorer regenerates synthetic waveforms in memory, verifies the input and output image hashes, then reconstructs and scores every capture offline.

```sh
python -m zipfile -e archives/spectrogram-controls-inputs.zip reproduction/spectrogram-controls
cd reproduction/spectrogram-controls
python evaluate.py
python make_review.py
```

Open `results/nb3_20261210/listen.html` for the listening page. The same directory contains the regenerated CSV, JSON summaries, WAVs, and both figures. The scoring run used Python 3.14.4, NumPy 2.4.4, SciPy 1.17.1, Pillow 12.2.0, and Matplotlib 3.10.9. [Browse the Python scripts](../reproduction/spectrogram-controls/)

To repeat the 39 paid requests, use a separate checkout with `GEMINI_API_KEY` set. Open a shell in `reproduction/spectrogram-controls` and run the commands below. Pass `--capture replication` to the scorer and review script to process the new results.

```sh
python protocol.py
python run_api.py --capture replication --mode free
python run_api.py --capture replication --mode mask --task tone gap chirp
python run_api.py --capture replication --mode png
```
