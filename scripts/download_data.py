#!/usr/bin/env python3
"""Download Filament Challenge 2026 data from the Zenodo API.

Synthetic sequences (DOI 10.5281/zenodo.24190760 by default):
  each Sxxxx.zip is saved under <dest>/zips/ and extracted to <dest>/rec/Sxxxx/
  index.csv (and the other small metadata files) go to <dest>/synth/

Real sequence, no ground truth (DOI 10.5281/zenodo.21991618 by default):
  motility_assay_sequence_01.tif goes to <dest>/real/

Nothing is written outside <dest>. Re-running skips files whose size and MD5
already match the Zenodo record.

Examples (from the repository root):
  python scripts/download_data.py
  python scripts/download_data.py --dest data --records val
  python scripts/download_data.py --records S0003,S0005 --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_SYNTH = "24190760"  # 10.5281/zenodo.24190760
DEFAULT_REAL = "21991618"   # 10.5281/zenodo.21991618
REAL_NAME = "motility_assay_sequence_01.tif"
# Small dataset files used by the split / figure scripts. Zips are separate.
META_NAMES = ("index.csv", "CONTENTS.csv", "dataset.json", "dataset.yaml", "SHA256SUMS.txt", "calibration.json")
UA = "filament-challenge-2026-repro/1.0 (+https://zenodo.org)"


def api_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def record_files(record_id: str) -> list[dict]:
    data = api_json(f"https://zenodo.org/api/records/{record_id}")
    files = data.get("files") or []
    if not files:
        # Some API revisions only expose the files link.
        files = api_json(data["links"]["files"]).get("entries") or []
    return files


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checksum(raw: str | None) -> tuple[str | None, str | None]:
    if not raw or ":" not in raw:
        return None, None
    algo, digest = raw.split(":", 1)
    return algo.lower(), digest


def download(url: str, dest: str, size: int | None, md5: str | None, retries: int = 4) -> str:
    """Download url to dest. Returns 'skip' or 'download'."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.isfile(dest) and (size is None or os.path.getsize(dest) == size):
        if md5 is None or file_md5(dest) == md5:
            return "skip"
    tmp = dest + ".part"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            if size is not None and os.path.getsize(tmp) != size:
                raise IOError(f"size mismatch for {os.path.basename(dest)}: got {os.path.getsize(tmp)} expected {size}")
            if md5 is not None and file_md5(tmp) != md5:
                raise IOError(f"md5 mismatch for {os.path.basename(dest)}")
            os.replace(tmp, dest)
            return "download"
        except (urllib.error.URLError, TimeoutError, OSError, IOError) as exc:
            last_err = exc
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"failed to download {url}: {last_err}")


def safe_extract(zip_path: str, dest: str) -> None:
    dest_abs = os.path.abspath(dest)
    os.makedirs(dest_abs, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            target = os.path.abspath(os.path.join(dest_abs, info.filename))
            if target != dest_abs and not target.startswith(dest_abs + os.sep):
                raise RuntimeError(f"unsafe path in {zip_path}: {info.filename}")
        zf.extractall(dest_abs)


def record_ready(rec_dir: str, record_id: str) -> bool:
    base = os.path.join(rec_dir, record_id)
    return os.path.isfile(os.path.join(base, "stack.tif")) and os.path.isfile(os.path.join(base, "mask.tif"))


def wanted_ids(arg: str, split_file: str) -> set[str] | None:
    """None means every Sxxxx.zip. Otherwise a set of record ids."""
    key = arg.strip().lower()
    if key == "all":
        return None
    if key in ("val", "train"):
        with open(split_file) as f:
            split = json.load(f)
        return set(split[key])
    ids = []
    for part in arg.split(","):
        part = part.strip()
        if not part:
            continue
        ids.append(part if part.upper().startswith("S") else f"S{int(part):04d}")
    if not ids:
        raise SystemExit(f"no record ids in {arg!r}")
    return set(ids)


def fetch_one(item: dict, dest: str, rec_dir: str) -> str:
    key = item["key"]
    size = item.get("size")
    algo, digest = parse_checksum(item.get("checksum"))
    md5 = digest if algo in (None, "md5") else None
    url = item.get("links", {}).get("self") or item.get("links", {}).get("content")
    if not url:
        raise RuntimeError(f"no download link for {key}")
    if key.lower().endswith(".zip") and key[:-4].upper().startswith("S"):
        rid = os.path.splitext(key)[0]
        zip_path = os.path.join(dest, "zips", key)
        action = download(url, zip_path, size, md5)
        if not record_ready(rec_dir, rid):
            safe_extract(zip_path, rec_dir)
            action = action if action == "download" else "extract"
        return f"{key}: {action}"
    meta_path = os.path.join(dest, "synth", key)
    action = download(url, meta_path, size, md5)
    return f"{key}: {action}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=os.path.join(ROOT, "data"), help="data root (default: <repo>/data)")
    ap.add_argument("--synth-record", default=DEFAULT_SYNTH, help="Zenodo record id for the synthetic set")
    ap.add_argument("--real-record", default=DEFAULT_REAL, help="Zenodo record id for the real sequence")
    ap.add_argument("--records", default="all", help="all | val | train | comma-separated ids (S0003,S0005)")
    ap.add_argument("--split-file", default=os.path.join(ROOT, "configs", "split.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--real-only", action="store_true")
    a = ap.parse_args()

    dest = os.path.abspath(a.dest)
    rec_dir = os.path.join(dest, "rec")
    os.makedirs(os.path.join(dest, "zips"), exist_ok=True)
    os.makedirs(os.path.join(dest, "synth"), exist_ok=True)
    os.makedirs(os.path.join(dest, "real"), exist_ok=True)

    jobs: list[dict] = []
    if not a.real_only:
        ids = wanted_ids(a.records, a.split_file)
        files = record_files(a.synth_record)
        for item in files:
            key = item.get("key", "")
            if key in META_NAMES:
                jobs.append(item)
            elif key.lower().endswith(".zip") and os.path.splitext(key)[0].upper().startswith("S"):
                rid = os.path.splitext(key)[0]
                if ids is None or rid in ids:
                    jobs.append(item)
        missing = []
        if ids is not None:
            have = {os.path.splitext(j["key"])[0] for j in jobs if j.get("key", "").endswith(".zip")}
            missing = sorted(ids - have)
        if missing:
            raise SystemExit(f"synthetic record {a.synth_record} has no zip for: {', '.join(missing)}")
        print(f"synthetic {a.synth_record}: {sum(1 for j in jobs if j['key'].endswith('.zip'))} zips + metadata -> {dest}", flush=True)

    if not a.skip_real:
        real_files = record_files(a.real_record)
        match = [f for f in real_files if f.get("key") == REAL_NAME]
        if not match:
            names = ", ".join(f.get("key", "?") for f in real_files)
            raise SystemExit(f"{REAL_NAME} not in Zenodo record {a.real_record} (found: {names})")
        item = match[0]
        # stash a marker so fetch_one treats it as a plain file into dest/real, not dest/synth
        item = dict(item)
        item["_real"] = True
        jobs.append(item)
        print(f"real {a.real_record}: {REAL_NAME} -> {os.path.join(dest, 'real')}", flush=True)

    def run(item: dict) -> str:
        if item.get("_real"):
            size = item.get("size")
            algo, digest = parse_checksum(item.get("checksum"))
            md5 = digest if algo in (None, "md5") else None
            url = item["links"]["self"]
            path = os.path.join(dest, "real", REAL_NAME)
            action = download(url, path, size, md5)
            return f"{REAL_NAME}: {action}"
        return fetch_one(item, dest, rec_dir)

    errors = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futs = {pool.submit(run, item): item.get("key") for item in jobs}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                print(fut.result(), flush=True)
            except Exception as exc:
                errors.append(f"{key}: {exc}")
                print(f"ERROR {key}: {exc}", file=sys.stderr, flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} download(s) failed")

    n_rec = len([d for d in os.listdir(rec_dir) if os.path.isdir(os.path.join(rec_dir, d))]) if os.path.isdir(rec_dir) else 0
    real_ok = os.path.isfile(os.path.join(dest, "real", REAL_NAME))
    print(f"done: {n_rec} records in {rec_dir}; real tif {'yes' if real_ok else 'no'}", flush=True)


if __name__ == "__main__":
    main()
