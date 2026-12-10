"""Run the locally cached, original Hybrid Transformer Demucs model on all test mixtures."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from scipy.io import wavfile
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

from prepare import CASES, FIXTURES, MODEL_RATE, RATE, png, resample, wav


def main():
    weights = Path(torch.hub.get_dir()) / "checkpoints" / "955717e8-8726e21a.th"
    if not weights.is_file():
        raise FileNotFoundError(f"local htdemucs weights missing: {weights}")
    model = get_model("htdemucs").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(12010)
    model.to(device)
    records = []
    for ident in CASES:
        if ident == "R":
            continue
        path = FIXTURES / f"{ident}_mix_44k.wav"
        rate, x = wavfile.read(path)
        assert rate == MODEL_RATE == model.samplerate
        x = torch.from_numpy(x).repeat(2,1)
        ref = x.mean(0)
        start = time.perf_counter()
        with torch.inference_mode():
            sources = apply_model(model, ((x-ref.mean())/ref.std())[None], device=device,
                                  shifts=0, split=True, overlap=0.25, progress=False)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        sources = (sources * ref.std().item() + ref.mean().item()).cpu().numpy().mean(axis=1)
        v = sources[model.sources.index("vocals")]
        y = resample(v)
        wav(FIXTURES / f"{ident}_demucs_44k.wav", MODEL_RATE, v)
        wav(FIXTURES / f"{ident}_demucs.wav", RATE, y)
        png(y, FIXTURES / f"{ident}_demucs.png")
        records.append({"id":ident, "seconds":elapsed, "input_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
        print(ident, device, round(elapsed,3), len(y), float(abs(y).max()), flush=True)
    payload = {"model":"htdemucs", "package":importlib.metadata.version("demucs"), "pytorch":torch.__version__,
               "device":device, "gpu":torch.cuda.get_device_name(0) if device == "cuda" else None,
               "model_rate": MODEL_RATE, "channels":2, "mono_duplicated":True, "shifts":0, "chunk_overlap":0.25,
               "weight_file":weights.name, "weight_sha256":hashlib.sha256(weights.read_bytes()).hexdigest(), "trials":records}
    (FIXTURES/"demucs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
