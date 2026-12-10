"""Collect the preregistered 24 Nano Banana 3 mask responses with bounded spend."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import random
import time
import urllib.error
import urllib.request

from PIL import Image

from prepare import FIXTURES, ROOT


MODEL = "gemini-nano-banana-3"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
REVISION = "2026-05-20"
CAPTURE = ROOT / "api"
BUDGET_USD = 2.0
RESERVE_PER_UNKNOWN_USD = 0.08
GENERATION = {"thinking_level":"minimal"}
FORMAT = {"type":"image", "mime_type":"image/png", "image_size":"1K", "aspect_ratio":"1:1"}

GEOMETRY = (
    "The supplied pictures are actual grayscale linear-frequency STFT magnitudes. Each is exactly 1024 by 1024. "
    "Time runs left to right (0 to 5.11 seconds). Frequency runs bottom to top (0 to 7984.375 Hz). "
    "Black is -78 dBFS, white is 0 dBFS. All inputs share the same physical axes and scale. "
    "Return exactly one 1024 by 1024 opaque grayscale mask image. Its pixels must coincide exactly with the first image, "
    "with no shift, crop, external margins, rotation, axes, text, symbols or color. Do not reproduce the input picture's "
    "spectral brightness in your output: white means confident membership in the target class, black means nonmembership, "
    "and intermediate gray means uncertainty. Leave empty background black."
)
ABC = (
    "The first image is the test mixture of sung human voice and backing instruments. Mark the time-frequency bins in which "
    "the singing voice is the dominant source, including its moving harmonic trajectories and consonants. Exclude drum impacts, "
    "stationary or rhythmically repeated synth lines, pitched instruments, and regions without singing. Work on the first image only."
)
D = (
    "The first image is a local separator's estimated singing-voice stem. Mark ONLY bins that most likely contain residual "
    "instrumental accompaniment, such as isolated drum or synth patterns, with little protected voice energy. Mark those white. "
    "Keep black any sung voice, its changing harmonic and onset structure, audible breaths, and every region where removing "
    "energy may damage singing. If you see no confident residual accompaniment, return an all-black mask."
)
REFERENCE_TEXT = {
    "A":"",
    "B":"The second image is a separate example of isolated voice from a different song. Use it only as a cue to the visual features of singing. Do not copy its timing or contours.",
    "C":"The second and third images are a labelled example from a different song: mixture first, then the corresponding isolated voice. Use the pair to understand which structures carry voice. Do not copy the example's timing or contours.",
    "D":"",
}


def plan():
    jobs = [(track, condition, run) for track in ("T1", "T2", "T3") for condition in "ABCD" for run in (1,2)]
    random.Random(1201026).shuffle(jobs)
    return jobs


def stem_for(job):
    track, condition, run = job
    return f"{track}_{condition}_{run}"


def request_for(job):
    track, condition, run = job
    images = [("test Demucs estimated voice" if condition=="D" else "test mixture",
               FIXTURES/f"{track}_{'demucs' if condition=='D' else 'mix'}.png")]
    if condition == "C":
        images.append(("example mixture from another song", FIXTURES/"R_mix.png"))
    if condition in "BC":
        images.append(("example isolated vocals from another song", FIXTURES/"R_vocals.png"))
    payload = []
    image_info = []
    for number,(role,p) in enumerate(images,1):
        b = p.read_bytes()
        payload.extend(({"type":"text", "text":f"Image {number}: {role}."},
                        {"type":"image", "mime_type":"image/png", "data":base64.b64encode(b).decode("ascii")}))
        image_info.append({"role":role, "path":p.name, "sha256":hashlib.sha256(b).hexdigest()})
    prompt = "\n".join(t for t in (GEOMETRY, D if condition=="D" else ABC, REFERENCE_TEXT[condition]) if t)
    payload.append({"type":"text", "text":prompt})
    body = {"model":MODEL, "store":False, "generation_config":GENERATION, "response_format":FORMAT, "input":payload}
    notes = {"track":track, "condition":condition, "repeat":run, "model_requested":MODEL, "inputs":image_info,
             "prompt":prompt, "endpoint":ENDPOINT, "api_revision":REVISION, "generation_config":GENERATION,
             "response_format":FORMAT, "store":False}
    return body, notes


def cost(usage):
    total_out = usage.get("total_output_tokens",0)
    img = sum(part["tokens"] for part in usage.get("output_tokens_by_modality",[]) if part["modality"].lower()=="image")
    saved = usage.get("total_cached_tokens",0)
    total_in = usage.get("total_input_tokens",0)
    thought = usage.get("total_thought_tokens",0)
    return (1.50*(total_in-saved) + 0.15*saved + 7.50*(max(0,total_out-img)+thought) + 30.0*img)/1_000_000


def write_json(path, value):
    part = path.with_suffix(path.suffix+".part")
    part.write_text(json.dumps(value,ensure_ascii=False,indent=2), encoding="utf-8")
    part.replace(path)


def collect(job, key):
    stem = stem_for(job)
    path = CAPTURE / f"{stem}.json"
    body, meta = request_for(job)
    meta["start_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, meta)
    start = time.perf_counter()
    try:
        req = urllib.request.Request(ENDPOINT, method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type":"application/json", "x-goog-api-key":key,
                                              "Api-Revision":REVISION})
        with urllib.request.urlopen(req, timeout=100) as response:
            meta["http_status"] = response.status
            payload = json.load(response)
        meta.update({k:payload[k] for k in ("id","model","status","usage","error") if k in payload})
        if "usage" in payload:
            meta["estimated_usd"] = cost(payload["usage"])
        imgs, texts = [], []
        for step in payload.get("steps",[]):
            if step.get("type") != "model_output":
                continue
            for content in step.get("content",[]):
                if content.get("type") == "image":
                    b = base64.b64decode(content["data"],validate=True)
                    image_file = CAPTURE/f"{stem}_{len(imgs)+1}.png"
                    try:
                        with Image.open(io.BytesIO(b)) as im:
                            im.load()
                            mime = im.format
                            size = list(im.size)
                            mode = im.mode
                        ext = {"PNG":"png", "JPEG":"jpg", "WEBP":"webp"}.get(mime,"bin")
                        image_file = image_file.with_suffix("."+ext)
                    except (OSError, ValueError):
                        image_file = image_file.with_suffix(".bin")
                        mime, size, mode = None,None,None
                    image_file.write_bytes(b)
                    imgs.append({"file":image_file.name, "size":size, "format":mime, "mode":mode,
                                 "sha256":hashlib.sha256(b).hexdigest(), "mime_type":content.get("mime_type")})
                elif content.get("type")=="text":
                    texts.append(content.get("text", "").replace(key,"[redacted]"))
        meta.update(images=imgs, text=texts)
    except urllib.error.HTTPError as error:
        meta["http_status"] = error.code
        msg = error.read().decode("utf-8","replace").replace(key,"[redacted]")
        try:
            meta["error"] = json.loads(msg).get("error",{}).get("message",msg)
        except ValueError:
            meta["error"] = msg[:2500]
    except (OSError, ValueError, KeyError) as error:
        meta["error"] = str(error).replace(key,"[redacted]")
    finally:
        meta["seconds"] = round(time.perf_counter()-start,3)
        write_json(path,meta)
    print(stem, meta.get("http_status"), [i["size"] for i in meta.get("images",[])],
          meta.get("estimated_usd"), meta.get("seconds"), str(meta.get("error",""))[:380], flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Save frozen manifest without submitting requests")
    parser.add_argument("--limit-new", type=int, default=24, help="Maximum new requests from the fixed plan this invocation")
    args = parser.parse_args()
    CAPTURE.mkdir(exist_ok=True)
    jobs = plan()
    fixed = [request_for(job)[1] for job in jobs]
    manifest = CAPTURE/"plan.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != fixed:
        raise RuntimeError("Frozen request plan differs from current inputs/configuration")
    write_json(manifest,fixed)
    if args.preview:
        print(f"Saved {len(jobs)} fixed requests; no submission", flush=True)
        return
    key = os.environ["GEMINI_API_KEY"]
    pending = [job for job in jobs if not (CAPTURE/f"{stem_for(job)}.json").exists()][:args.limit_new]
    old = [json.loads((CAPTURE/f"{stem_for(job)}.json").read_text(encoding="utf-8"))
           for job in jobs if (CAPTURE/f"{stem_for(job)}.json").exists()]
    spent = sum(meta.get("estimated_usd", RESERVE_PER_UNKNOWN_USD) for meta in old)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(pending),4):
            batch = pending[i:i+4]
            if spent+len(batch)*RESERVE_PER_UNKNOWN_USD>BUDGET_USD:
                raise RuntimeError(f"Cost guard would pass ${BUDGET_USD:.2f} with next group")
            responses = list(pool.map(lambda job:collect(job,key),batch))
            spent += sum(m.get("estimated_usd",RESERVE_PER_UNKNOWN_USD) for m in responses)
    print(f"Submit ledger including unknown-cost reserves: ${spent:.4f}",flush=True)


if __name__=="__main__":
    main()
