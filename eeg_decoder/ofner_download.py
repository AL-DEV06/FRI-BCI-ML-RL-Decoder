"""Download the configured Ofner imagery subset and verify publisher checksums."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import requests

from .baseline import write_json


def digest(path, algorithm):
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download_file(entry, destination):
    path = destination / entry["key"]
    url = "https://data.nemar.org/nm000173/v1.0.2/sourcedata/" + entry["key"]
    algorithm, checksum = entry["checksum"].split(":")
    if path.exists():
        if path.stat().st_size != entry["size"] or digest(path, algorithm) != checksum:
            raise ValueError(f"Existing file fails publisher verification: {path}")
    else:
        partial = path.with_suffix(".gdf.part")
        for attempt in range(8):
            try:
                with requests.Session() as client:
                    transfer_url = url
                    while not partial.exists() or partial.stat().st_size < entry["size"]:
                        start = partial.stat().st_size if partial.exists() else 0
                        end = min(start + 8 * 1024 * 1024, entry["size"]) - 1
                        headers = {"Range": f"bytes={start}-{end}"}
                        with client.get(transfer_url, headers=headers,
                                        stream=True, timeout=(30, 120)) as response:
                            response.raise_for_status()
                            expected = f"bytes {start}-{end}/{entry['size']}"
                            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                                raise ValueError("Server did not honor the requested byte range.")
                            transfer_url = response.url
                            with partial.open("ab") as stream:
                                for block in response.iter_content(256 * 1024):
                                    stream.write(block)
                if partial.stat().st_size != entry["size"] or digest(partial, algorithm) != checksum:
                    with partial.open("wb"):
                        pass
                    raise ValueError(f"Download checksum mismatch: {path.name}")
                partial.replace(path)
                break
            except (requests.RequestException, ValueError):
                if attempt == 7:
                    raise
                print(f"Resuming {path.name} after interrupted transfer ({attempt + 1}/8)", flush=True)
                time.sleep(min(2 * (attempt + 1), 10))
    print(f"Verified {path.name}", flush=True)
    return {"file": path.name, "bytes": entry["size"], "publisher_checksum": entry["checksum"],
            "sha256": digest(path, "sha256"), "url": url, "publisher_url": entry["links"]["self"]}


def download(config):
    destination = Path(config["data_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "record.json"
    if not manifest.exists():
        response = requests.get("https://zenodo.org/api/records/834976", timeout=60)
        response.raise_for_status()
        write_json(manifest, response.json())
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Unexpected dataset license.")
    by_name = {entry["key"]: entry for entry in record["files"]}
    names = [f"motorimagination_subject{s}_run{r}.gdf" for s in config["subjects"]
             for r in config["training_runs"] + config["test_runs"]]
    entries = [by_name[name] for name in names]
    print(f"Imagery subset: {len(entries)} files, {sum(e['size'] for e in entries) / 1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(max_workers=6) as executor:
        verified = list(executor.map(lambda entry: download_file(entry, destination), entries))
    write_json(destination / "verified_manifest.json", {
        "dataset_doi": "10.5281/zenodo.834976", "license": "CC-BY-4.0",
        "paper_doi": "10.1371/journal.pone.0182578", "files": verified,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ofner2017.json"))
    args = parser.parse_args()
    download(json.loads(args.config.read_text(encoding="utf-8")))
