"""Send synthetic spectrum PNGs to the Gemini Developer API, with resumable captures."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
import time
import urllib.error
import urllib.request

from PIL import Image

from protocol import CASES, COMMON, FIXTURES, PROMPTS, RESULTS


MODEL = "gemini-nano-banana-3"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
INTERACTIONS = "https://generativelanguage.googleapis.com/v1beta/interactions"


def image_part(path, role=None):
    blob = path.read_bytes()
    part = {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(blob).decode("ascii")}}
    if role:
        part["imageMetadata"] = {"referenceType": role}
    return part, {"file": path.name, "sha256": sha256(blob).hexdigest(), "role": role}


def output_parts(data, mode, meta):
    if mode == "png":
        meta.update({k: data[k] for k in ("id", "model", "status", "usage") if k in data})
        for step in data.get("steps", []):
            if step.get("type") == "model_output":
                for content in step.get("content", []):
                    if content.get("type") == "image":
                        yield {"inlineData": {"data": content["data"], "mimeType": content["mime_type"]}}
                    elif content.get("type") == "text":
                        yield {"text": content["text"]}
        return
    meta.update({k: data[k] for k in ("modelVersion", "responseId", "usageMetadata", "promptFeedback") if k in data})
    for candidate in data.get("candidates", []):
        meta["finish_reason"] = candidate.get("finishReason")
        yield from (p for p in candidate.get("content", {}).get("parts", []) if not p.get("thought"))


def run(key, folder, task, mode, repeat):
    stem = f"{task}_{mode}_{repeat:02d}"
    info_path = folder / f"{stem}.json"
    if info_path.exists() and json.loads(info_path.read_text(encoding="utf-8")).get("image"):
        print(stem, "cached", flush=True)
        return True

    case = CASES[task]
    base, base_info = image_part(FIXTURES / f"{case}_input.png", "BASE_IMAGE" if mode == "mask" else None)
    parts, inputs = [base], [base_info]
    prompt = COMMON + PROMPTS[task]
    if mode == "mask":
        mask, mask_info = image_part(FIXTURES / f"{case}_mask.png", "MASK")
        parts.append(mask)
        inputs.append(mask_info)
        prompt += " The binary mask marks eligible edit pixels in white."
    parts.append({"text": prompt})
    config = {"responseModalities": ["TEXT", "IMAGE"]}
    if mode == "free":
        config["imageConfig"] = {"imageSize": "1K", "aspectRatio": "1:1"}
    endpoint = URL
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    request = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}
    if mode == "png":
        endpoint = INTERACTIONS
        headers["Api-Revision"] = "2026-05-20"
        config = {"type": "image", "mime_type": "image/png", "image_size": "1K", "aspect_ratio": "1:1"}
        request = {"model": MODEL, "store": False, "response_format": config, "input": [
            {"type": "image", "mime_type": "image/png", "data": base["inlineData"]["data"]},
            {"type": "text", "text": prompt},
        ]}
    meta = {"task": task, "fixture": case, "repeat": repeat, "mode": mode, "model_requested": MODEL,
            "start_utc": datetime.now(timezone.utc).isoformat(), "prompt": prompt,
            "inputs": inputs, "generation_config": config, "endpoint": endpoint}
    if mode == "png":
        meta.update(api_revision=headers["Api-Revision"], store=request["store"])
    start = time.monotonic()
    try:
        req = urllib.request.Request(endpoint, data=json.dumps(request).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=150) as response:
            meta["http_status"] = response.status
            data = json.load(response)
        for part in output_parts(data, mode, meta):
            if "text" in part:
                meta.setdefault("text", []).append(part["text"].replace(key, "[redacted]"))
            inline = part.get("inlineData", {})
            if "image" in meta or not inline.get("mimeType", "").startswith("image/"):
                continue
            blob = base64.b64decode(inline["data"], validate=True)
            with Image.open(io.BytesIO(blob)) as image:
                image.load()
                extension = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[image.format]
                filename = f"{stem}.{extension}"
                image_info = dict(image=filename, image_size=list(image.size), image_mode=image.mode,
                                  image_format=image.format, mime_type=inline["mimeType"], sha256=sha256(blob).hexdigest())
            (folder / filename).write_bytes(blob)
            meta.update(image_info)
    except urllib.error.HTTPError as error:
        meta["http_status"] = error.code
        body = error.read().decode("utf-8", "replace").replace(key, "[redacted]")
        try:
            meta["error"] = json.loads(body).get("error", {}).get("message", body)[:1200]
        except ValueError:
            meta["error"] = body[:1200]
    except (OSError, ValueError) as error:
        meta["error"] = str(error).replace(key, "[redacted]")[:1200]
    finally:
        meta["seconds"] = round(time.monotonic() - start, 3)
        info_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(stem, meta.get("http_status"), meta.get("image_size"), meta.get("seconds"), meta.get("error", ""), flush=True)
    return "image" in meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", default="nb3_20261210")
    parser.add_argument("--task", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--mode", choices=["free", "mask", "png"], default="free")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "mask" and not set(args.task) <= {"tone", "gap", "chirp"}:
        parser.error("mask mode supports tone, gap and chirp")
    key = os.environ.get("GEMINI_API_KEY")
    if not key or not key.strip():
        parser.error("GEMINI_API_KEY must be set")
    folder = RESULTS / args.capture
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, key, folder, task, args.mode, repeat)
                   for task in args.task for repeat in range(1, args.repeats+1)]
        results = [future.result() for future in futures]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
