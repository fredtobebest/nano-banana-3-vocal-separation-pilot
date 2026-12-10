"""Download published, independent CC0 production stems (not separation outputs)."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request


SOURCES = Path(__file__).resolve().parent / "sources"
INDEX_URL = "https://raw.githubusercontent.com/ichbinsoftware/everythingisfree/main/index.js"
SELECTED = {
    "Hydrogen": ("VOX LEAD", "BGVOX HARMONY", "MINILOGUE SYNTH", "MAIN DRUMS", "DRUMS BREAK 1", "BEEPS"),
    "Lithium": ("VOX LEAD", "BGVOX MAIN", "MELODY PAD", "FILL PIANO", "PLUCK", "MINILOGUE_SYNTH", "KICK", "HOUSE BEAT", "SY BASS", "INTRO DRUMS", "HATS", "ALT HH", "BREAK BEAT", "ARP DIST", "BEEP", "ECHO PAD", "HAT FILL", "TOMS"),
    "Sodium": ("VOX LEAD", "BGVOX OOH", "MINILOGUE_SYNTH", "K & SN", "BASS STAB", "PLUCK", "SY BASS", "KICK", "SLOW BEAT", "HH", "ALT HATS", "CLAP", "GLITCH HH", "HIGH STABS", "TOPS", "FILL BUILD", "SLIDE", "SWEEPS", "FAST HATS", "TRANSISTION"),
    "Rubidium": ("VOX LEAD", "BGVOX", "MINILOGUE_SYNTH", "PLUCK", "DRUMS MAIN", "DRUMS 2", "MELODY BREAK"),
}


def fetch(name, url):
    path = SOURCES / name
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=50) as response, part.open("wb") as out:
            if response.status != 200:
                raise ValueError(f"expected complete HTTP 200, got {response.status} ({response.headers.get('Content-Range')})")
            for block in iter(lambda: response.read(256*1024), b""):
                out.write(block)
        part.replace(path)
    blob = path.read_bytes()
    if name.endswith(".m4a") and (len(blob) < 65536 or blob[4:8] != b"ftyp"):
        raise ValueError(f"unexpected audio payload for {name}")
    print(name, len(blob), flush=True)
    return {"name": name, "url": url, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def main():
    SOURCES.mkdir(exist_ok=True)
    fetch("album_index.js", INDEX_URL)
    text = (SOURCES / "album_index.js").read_text(encoding="utf-8")
    entries = {}
    for name, url in re.findall(r'\{ name: "([^"]+_Stem_[^"]+)", streamUrl: "([^"]+)"', text):
        key = name.split("_Stem_", maxsplit=1)
        track = key[0].split(".", maxsplit=1)[1]
        entries[(track, key[1])] = (name + ".m4a", urllib.parse.quote(url, safe=":/"))
    jobs = [entries[track, stem] for track, stems in SELECTED.items() for stem in stems]
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch, name, url): (name, url) for name, url in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                records.append(future.result())
            except (OSError, ValueError) as error:
                name, url = futures[future]
                print("ERROR", name, str(error), flush=True)
                records.append({"name": name, "url": url, "error": str(error)})
    (SOURCES / "downloads.json").write_text(json.dumps(sorted(records, key=lambda r: r["name"]), indent=2), encoding="utf-8")
    return int(any("error" in row for row in records))


if __name__ == "__main__":
    raise SystemExit(main())
