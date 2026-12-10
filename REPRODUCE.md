# Reproducing the pilot

The [report](README.md), [trial scores](data/trials.csv), [listening choices](data/listening.csv), and [request plan](data/request-plan.json) are readable directly in this repository.

## Score the archived runs

1. Download [reproduction.zip](reproduction.zip) and the three mask archives for [T1](nb3-masks-t1.zip), [T2](nb3-masks-t2.zip), and [T3](nb3-masks-t3.zip). Extract all four into the same directory. The mask archives add PNG files under the `api/` directory.
2. Use a Python environment with NumPy, SciPy, Pillow, and Matplotlib, and put FFmpeg on `PATH`.
3. Run the following commands from the extracted directory. The source download step retrieves the CC0 production stems used to derive the reference pitch tracks. Scoring uses the archived Demucs outputs and the 24 archived NB3 masks.

```sh
python fetch_sources.py
python score.py
python geometry_probe.py
python review.py
```

The script writes the scores, figures, and local listening page to `results/`. The original excerpt boundaries and source-stem checksums are in [data/excerpts.json](data/excerpts.json). The listening preferences are available in [data/listening.csv](data/listening.csv).

## Inspect the request plan or run a new experiment

`python collect.py --preview` checks the saved prompts and image hashes. To regenerate the Demucs baseline, run `python demucs_infer.py` in an environment with Demucs 4.0.1, PyTorch, and the `htdemucs` model weights. The archived baseline and weights are documented in [data/demucs.json](data/demucs.json).

For new model responses, keep the archive and use a separate working copy with an empty `api/` directory. Set `GEMINI_API_KEY` locally, then run `python collect.py --preview` and `python collect.py`. The second command submits paid Gemini requests. The [model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-nano-banana-3) gives the API configuration and pricing.

The original music stems come from Software-Entwicklungskit’s *Everything Is Free*. The artist provides them under CC0. [Source stems and license](https://github.com/ichbinsoftware/everythingisfree)
