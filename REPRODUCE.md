# Reproducing the pilot

The [report](README.md), [trial scores](data/trials.csv), and [listening choices](data/listening.csv) are readable directly in this repository. [reproduction/](reproduction/) contains the Python scripts, [request plan](reproduction/api/plan.json), per-run JSON records, and input manifests. [archives/](archives/) contains the evaluation WAVs and PNGs and the original model outputs.

## Score the archived runs

Clone the repository or download its source ZIP. Use a Python environment with NumPy, SciPy, Pillow, and Matplotlib, and put FFmpeg on `PATH`. Run the commands below from the repository root. The four archives populate `reproduction/fixtures/` and `reproduction/api/` with WAVs and PNGs. The source download step retrieves the CC0 production stems used to derive the reference pitch tracks. Scoring uses the archived Demucs outputs and all 24 archived NB3 masks.

```sh
python -m zipfile -e archives/evaluation-inputs.zip reproduction
python -m zipfile -e archives/nb3-masks-t1.zip reproduction
python -m zipfile -e archives/nb3-masks-t2.zip reproduction
python -m zipfile -e archives/nb3-masks-t3.zip reproduction
cd reproduction
python fetch_sources.py
python score.py
python geometry_probe.py
python review.py
```

The scripts write scores, figures, and the local listening page to `reproduction/results/`. The original excerpt boundaries and source-stem checksums are in [data/excerpts.json](data/excerpts.json).

## Inspect the request plan or run a new experiment

After extracting the inputs, run `python reproduction/collect.py --preview` to check the saved prompts and image hashes. To regenerate the Demucs baseline, run `python reproduction/demucs_infer.py` in an environment with Demucs 4.0.1, PyTorch, and the `htdemucs` model weights. The archived baseline and weights are documented in [data/demucs.json](data/demucs.json).

For new model responses, use a separate working copy with the evaluation inputs extracted and an empty `reproduction/api/` directory. Set `GEMINI_API_KEY` locally, then run `python reproduction/collect.py --preview` and `python reproduction/collect.py`. The second command submits paid Gemini requests. The [model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-nano-banana-3) gives the API configuration and pricing.

The [spectrogram editing appendix](docs/spectrogram-controls.md#reproduce) has its own synthetic inputs and offline scoring commands for the 39 earlier image edits.

## License and source credits

The project's original code and documentation are available under the [MIT License](LICENSE). The original music stems and source album index come from Software-Entwicklungskit’s *Everything Is Free*, published under [CC0 1.0](https://github.com/ichbinsoftware/everythingisfree/blob/main/LICENSE). The archives also contain Gemini API outputs preserved as experiment records.
