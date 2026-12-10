**English** · [中文](README.zh.md) · [日本語](README.ja.md)

# Can Nano Banana 3 separate vocals from a spectrogram?

![Median SI-SDR was 0.02 dB for the original mixture, 1.65 dB for NB3 with only the mixture, 0.87 dB with a vocal reference, 1.01 dB with a paired reference, 11.49 dB for raw Demucs, and 15.21 dB for the oracle ratio mask. NB3 post-processing lowered paired SI-SDR by a median of 4.70 dB. Blind listening favored raw Demucs on both criteria in all six pairs.](figures/results-at-a-glance.png)

Turning audio into a spectrogram lets an image model draw selections directly on sound. I wanted to test two things: whether that is enough to isolate singing vocals from a music mix, and whether an image model can clean up leftover accompaniment in a Demucs vocal track.

**Raw Demucs won across all three test excerpts.** Every one of the six post-processing runs with Nano Banana 3 (NB3) lowered SI-SDR, with a median drop of **4.70 dB**. In loudness-matched blind listening, raw Demucs also won all six pairs for both more natural, intact vocals and less audible bleed. Showing NB3 reference spectrograms from another song occasionally helped it locate vocal regions, though the effect varied across tracks and came with a clear trade-off between preserving vocals and suppressing accompaniment.

[Trial-level scores](data/trials.csv) · [Listening choices](data/listening.csv) · [Model prompts](data/request-plan.json) · [Source stems and excerpt boundaries](data/excerpts.json) · [Reproduction guide and scripts](REPRODUCE.md) · [Appendix: spectrogram editing controls](docs/spectrogram-controls.md#english) · [License](LICENSE)

## Setup and source material

I built the test mixes from the original vocal and instrument stems of Software-Entwicklungskit’s CC0 album *Everything Is Free*, keeping the unmixed stems as ground-truth references for scoring. Each excerpt is 5.11 seconds long, spanning different rhythms and vocal-to-accompaniment balances. The reference excerpt comes from a fourth song on the same album and shares no stems with the test tracks. [Original stems and CC0 license](https://github.com/ichbinsoftware/everythingisfree) · [Album credits](https://software-entwicklungskit.bandcamp.com/album/everything-is-free)

| Excerpt | Track and time range (s) | Vocals relative to accompaniment |
| --- | --- | ---: |
| T1 | Hydrogen, 111.50–116.61 | +3.0 dB |
| T2 | Lithium, 280.00–285.11 | 0.0 dB |
| T3 | Sodium, 253.50–258.61 | −3.0 dB |
| Reference | Rubidium, 117.00–122.11 | 0.0 dB |

| Condition | Spectrograms shown to NB3 | Audio processing |
| --- | --- | --- |
| A | Test mixture | Convert the marked vocal regions into a gain mask and apply it to the mixture’s complex spectrum. |
| B | Test mixture + isolated vocals from the reference song | Same as A. |
| C | Test mixture + matched mixture and isolated-vocal pair from the reference song | Same as A (B and C share the same isolated vocal image). |
| D | Demucs vocal estimate | Attenuate regions marked as possible accompaniment by up to 12 dB in the Demucs complex spectrum. |
| Baseline | — | Original `htdemucs` vocal output from Demucs 4.0.1. |

All spectrograms shared the same time, frequency, and intensity scales: 16 kHz mono audio analyzed with a 1,024-sample Hann window and 160-sample hop, mapping −78 to 0 dBFS onto 1,024 × 1,024 grayscale PNGs. Output brightness controlled only the gain at each time-frequency bin, while audio reconstruction kept the original phase. Demucs processed the same mixture at 44.1 kHz with the mono signal duplicated to two channels, and its output was resampled to 16 kHz for scoring. [Demucs](https://github.com/facebookresearch/demucs) · [Model and weights used](data/demucs.json)

I ran conditions A–D twice per excerpt and scored all 24 completed runs. Median request time was **9.26 seconds** (**8.33–15.08 seconds**, including network round trip and saving the image), with an estimated total cost of **US$0.9875** based on API-reported usage. [Gemini model and pricing](https://ai.google.dev/gemini-api/docs/models/gemini-nano-banana-3)

## Reference images helped with some masks, but not reliably

Adding an isolated vocal reference in B improved mean mask ranking over A on two of the three excerpts, measured by average precision (AP)—how well the mask ranks vocal-dominant bins above accompaniment-dominant ones. B beat a simple mixture-brightness baseline in **5 of 6** runs, compared with **3 of 6** for A. At the waveform level, however, B improved mean SI-SDR over A on only one excerpt.

| Condition | Median SI-SDR ↑ | Median mask AP ↑ | Change in vocal energy | Change in accompaniment energy |
| --- | ---: | ---: | ---: | ---: |
| Mixture | 0.02 dB | — | 0 dB | 0 dB |
| A | 1.65 dB | 0.589 | −2.05 dB | −2.78 dB |
| B | 0.87 dB | 0.577 | −3.46 dB | −5.78 dB |
| C | 1.01 dB | 0.515 | −2.24 dB | −1.16 dB |
| Demucs | 11.49 dB | — | — | — |
| Ratio mask computed from the original stems | 15.21 dB | — | −0.31 dB | −18.02 dB |

Each column reports its own median (six runs each for A, B, and C; three excerpts for the rest). AP is evaluated on bins where at least one ground-truth stem reaches −55 dBFS and the two stems differ in power by at least 3 dB. SI-SDR measures waveform similarity to the isolated vocals, while applying the same mask separately to the unmixed vocal and accompaniment stems gives the energy change for each source. [SI-SDR definition](https://arxiv.org/abs/1811.02508)

Using a paired reference in C changed mean SI-SDR relative to B by **−0.33, +1.29, and −2.40 dB** on T1, T2, and T3—hardly a consistent win. Still, the first T2 run makes the listening trade-off easy to hear: C sounded more intact on vocals, whereas B left less audible accompaniment. The stem breakdown explains why: C attenuated vocals by **3.48 dB** and accompaniment by **4.10 dB**, while B cut much deeper at **7.37 dB** and **10.09 dB**.

[T2 mixture](audio/t2-mixture.wav) · [Isolated vocals](audio/t2-reference-vocals.wav) · [A](audio/t2-a.wav) · [B](audio/t2-b.wav) · [C](audio/t2-c.wav) · [Demucs](audio/t2-demucs.wav) · [D](audio/t2-d.wav)

These audition clips come from the first run and are loudness-matched to **−24.85 LUFS**; all metrics in the tables use the original levels.

## Post-processing Demucs cut the vocals even harder than the bleed

In condition D, regions NB3 marked as leftover accompaniment frequently overlapped vocal harmonics, ending up attenuating vocals even more than accompaniment. Grouping bins by which source dominates in the original stems, Demucs output energy dropped by a median of **8.70 dB** in vocal-dominant bins versus **7.73 dB** in accompaniment-dominant bins across the six runs.

| Demucs post-processing | Median change in SI-SDR | Energy change in vocal-dominant bins | Energy change in accompaniment-dominant bins |
| --- | ---: | ---: | ---: |
| D, attenuation capped at 12 dB | −4.70 dB | −8.70 dB | −7.73 dB |
| Same mask, attenuation capped at 3 dB | −0.38 dB | −2.23 dB | −2.03 dB |
| Mask computed from the isolated vocal reference, capped at 12 dB | +2.88 dB | −0.13 dB | −6.33 dB |

Capping attenuation at 3 dB softened the vocal damage, yet SI-SDR still fell in all six runs. By contrast, an oracle mask derived from the isolated vocals improved Demucs by **+2.88 dB** under the same 12 dB cap. I also checked whether NB3 was spotting the right structures and simply drawing the mask a few pixels off: even after picking the small global shift with the highest AP against ground truth, all six post-processed runs still fell short of Demucs. That puts the bottleneck squarely on region selection—a natural next step would be testing source recognition and mask drawing separately to see where the error enters. [Mask comparison](figures/masks.png) · [Shift diagnostic](data/geometry-diagnostic.csv)

![Spectrograms of the mixture, isolated vocals, Demucs, and the first outputs from A–D](figures/spectrograms-run-1.png)

The figure shows 0–4 kHz, while the scores cover the full 0–8 kHz evaluation band. [Spectrograms from the second run](figures/spectrograms-run-2.png)

## Blind listening: judging vocals and bleed separately

I completed 12 loudness-matched blind comparisons (labeled X/Y in the player to avoid colliding with conditions A–D). For each excerpt, the primary comparisons paired raw Demucs against each of the two D runs, while A/B and B/C used the first run.

| Comparison | More natural, intact vocals | Less audible accompaniment |
| --- | --- | --- |
| Demucs / D, 6 pairs | Demucs 6 | Demucs 6 |
| A / B, 3 pairs | A 2, tie 1 | B 1, tie 2 |
| B / C, 3 pairs | C 2, tie 1 | B 1, tie 2 |

In short, keep the raw Demucs output—adding NB3 spectrogram post-processing does more harm than good here. The most interesting thread left to check is whether the vocal preference for paired reference C holds up on the second run, across wider vocal ranges, and with more listeners, given that this small pilot drew all four songs from one album with a single reference, prompt set, and listener. [All listening choices](data/listening.csv)
