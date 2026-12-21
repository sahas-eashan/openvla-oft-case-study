"""Download pinned RLDS suites and verify Hugging Face LFS SHA-256 digests.

Step 1 of the data pipeline.  Downloads the LIBERO Spatial and Goal suites of
``openvla/modified_libero_rlds`` (revision pinned in config/project.json) into
``data/rlds/`` and records every file's hash in ``manifests/dataset.json``.
Use ``--all-suites`` to also fetch Object and LIBERO-10.
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--all-suites", action="store_true")
args = parser.parse_args()
config = json.loads((root / "config/project.json").read_text())["dataset"]
suites = config["suites"] if not args.all_suites else [
    "libero_spatial_no_noops", "libero_goal_no_noops", "libero_object_no_noops", "libero_10_no_noops",
]
info = HfApi(token=False).dataset_info(config["repo_id"], revision=config["revision"], files_metadata=True)
selected = [file for file in info.siblings if any(file.rfilename.startswith(suite + "/") for suite in suites)]
required = sum(file.size or 0 for file in selected)
destination = root / "data/rlds"
destination.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(root).free < required + 15 * 2**30:
    raise RuntimeError("Download requires room for the dataset plus 15 GiB of free space.")
print(json.dumps({"suites": suites, "files": len(selected), "download_gib": round(required / 2**30, 2), "revision": info.sha}), flush=True)
snapshot_download(
    repo_id=config["repo_id"], repo_type="dataset", revision=info.sha,
    allow_patterns=[suite + "/**" for suite in suites] + ["README.md", ".gitattributes"],
    local_dir=destination, max_workers=2, token=False,
)
manifest = {"repo_id": config["repo_id"], "revision": info.sha, "suites": suites, "files": [],
            "verified_at_utc": datetime.now(timezone.utc).isoformat()}
# Verify each downloaded file against the upstream LFS SHA-256.
for file in selected:
    path = destination / file.rfilename
    if not path.is_file() or path.stat().st_size != file.size:
        raise RuntimeError(f"Missing or incomplete file: {file.rfilename}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    sha = digest.hexdigest()
    expected = file.lfs.sha256 if file.lfs else None
    if expected and sha != expected:
        raise RuntimeError(f"Checksum mismatch: {file.rfilename}")
    manifest["files"].append({"path": file.rfilename, "bytes": file.size, "sha256": sha, "upstream_sha256": expected})
    print(f"Verified {file.rfilename}", flush=True)
(root / "manifests/dataset.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("DATASET DOWNLOAD AND CHECKSUM VERIFICATION COMPLETE", flush=True)
