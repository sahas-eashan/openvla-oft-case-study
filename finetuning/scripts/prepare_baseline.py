"""Prepare an independent, verified Spatial checkpoint without changing old caches.

Creates ``checkpoints/spatial-baseline/``: a private copy of
``moojink/openvla-7b-oft-finetuned-libero-spatial`` at the revision pinned in
``config/project.json``, plus ``baseline_manifest.json`` listing every file's
SHA-256.  Every training/evaluation script re-checks these hashes before use,
so all four arms provably start from byte-identical source weights.
"""
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    config = json.loads((ROOT / "config/project.json").read_text())["baseline"]
    destination = ROOT / "checkpoints/spatial-baseline"
    if destination.exists():
        if (destination / "baseline_manifest.json").is_file():
            print(f"Prepared checkpoint already exists: {destination}; preserved without overwriting.")
            return
        raise RuntimeError(f"Unverified destination already exists; inspect it before proceeding: {destination}")
    info = HfApi(token=False).model_info(config["repo_id"], revision=config["cached_revision"], files_metadata=True)
    cached = Path(config["existing_cache"]).expanduser() / ("models--" + config["repo_id"].replace("/", "--")) / "snapshots" / info.sha
    files = [item for item in info.siblings if item.rfilename.endswith((".safetensors", ".json", ".py", ".pt", ".model")) and "/" not in item.rfilename]
    total = sum(item.size or 0 for item in files)
    if shutil.disk_usage(ROOT).free < total + 15 * 1024**3:
        raise RuntimeError("Insufficient space for an independent checkpoint plus 15 GiB reserve.")
    destination.mkdir()
    manifest = {"repo_id": config["repo_id"], "revision": info.sha, "files": [],
                "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
                "note": "Independent copies; OFT may synchronize config/modeling code in this working checkpoint."}
    for item in files:
        source = cached / item.rfilename
        # Large LFS weights: reuse an existing HF cache only if its hash matches upstream.
        if item.lfs and source.is_file() and source.stat().st_size == item.size:
            expected = item.lfs.sha256
            if sha256(source) != expected:
                raise RuntimeError(f"Cached weight hash mismatch: {item.rfilename}; old cache was not modified.")
        else:
            # Small config/code files may have been modified by a previous local loader.
            source = Path(hf_hub_download(config["repo_id"], item.rfilename, revision=info.sha,
                                        cache_dir=str(ROOT / "cache/baseline-download"), token=False))
        target = destination / item.rfilename
        # Real copy (not a hard link), so the working checkpoint can never alter the cache.
        subprocess.run(["cp", "--reflink=auto", "--", str(source.resolve()), str(target)], check=True)
        if source.samefile(target):
            raise RuntimeError("Working file unexpectedly shares the source inode")
        digest = sha256(target)
        if item.lfs and digest != item.lfs.sha256:
            raise RuntimeError(f"Copied file hash mismatch: {item.rfilename}")
        manifest["files"].append({"name": item.rfilename, "bytes": target.stat().st_size, "sha256": digest})
        print(f"Verified independent copy: {item.rfilename}", flush=True)
    stats = json.loads((destination / "dataset_statistics.json").read_text())
    assert "libero_spatial_no_noops" in stats
    for required in ["action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt", "model.safetensors.index.json"]:
        assert (destination / required).is_file(), required
    text = json.dumps(manifest, indent=2) + "\n"
    (destination / "baseline_manifest.json").write_text(text)
    (ROOT / "manifests/baseline_checkpoint.json").write_text(text)
    print(f"BASELINE PREPARED: {destination}", flush=True)


if __name__ == "__main__":
    main()
