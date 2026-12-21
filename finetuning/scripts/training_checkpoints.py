"""Atomic, complete resumable checkpoints; prune only this new run's own outputs.

A training checkpoint directory ``step-NNNNNN/`` contains:
  adapter_model.safetensors, adapter_config.json  - LoRA weights (PEFT format)
  action_head.pt, proprio_projector.pt            - fine-tuned auxiliary modules
  optimizer_rng.pt                                - AdamW moments + torch/CUDA RNG
  training_state.json                             - step, sampler cursor, best score, Python/NumPy RNG
  reference_prediction.pt                         - the policy's output on a fixed batch
  policy.json, dataset_statistics.json, processor files
  COMPLETE.json                                   - SHA-256 of every file above

It is written to ``step-NNNNNN.partial`` and renamed only once complete, so a
crash can never leave a half-written checkpoint that looks valid.
``reference_prediction.pt`` lets any later loader prove it reconstructed the
exact same policy (max |difference| <= 1e-3, in practice 0.0).
"""
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile

from drawer_data import sha256_file


def atomic_json(path, value):
    """Write JSON via temp file + fsync + rename, so readers never see a partial file."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     delete=False, encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    os.replace(temporary, path)


def check_disk(path, minimum_gib):
    """Stop before saving if the disk would drop below the configured reserve."""
    free = shutil.disk_usage(path).free
    if free < minimum_gib * 1024**3:
        raise RuntimeError(f"Only {free / 1024**3:.2f} GiB disk free; need {minimum_gib} GiB reserve")


def verify_checkpoint(path):
    """Check every file of a checkpoint against COMPLETE.json; return its training_state."""
    path = Path(path).resolve()
    complete = json.loads((path / "COMPLETE.json").read_text())
    required = {"adapter_model.safetensors", "action_head.pt", "proprio_projector.pt",
                "optimizer_rng.pt", "training_state.json", "policy.json", "reference_prediction.pt"}
    if not required.issubset(complete["files"]):
        raise ValueError("Incomplete training checkpoint; cannot resume")
    for name, digest in complete["files"].items():
        target = (path / name).resolve()
        # Guard against path traversal / symlinks inside a checkpoint.
        if target.parent != path or (path / name).is_symlink():
            raise ValueError("Unsafe checkpoint member path")
        if sha256_file(target) != digest:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
    return json.loads((path / "training_state.json").read_text())


def save_training_checkpoint(parent, step, policy, optimizer, reference_batch, state, policy_metadata):
    """Save a complete, resumable checkpoint for optimizer step ``step``."""
    import numpy as np
    import torch
    from lora_policy import action_forward, set_training
    from train_lora import save_policy

    parent = Path(parent).resolve()
    name = f"step-{step:06d}"
    if step < 0 or not re.fullmatch(r"step-\d{6}", name):
        raise ValueError("Invalid checkpoint step")
    destination, staging = parent / name, parent / (name + ".partial")
    if destination.exists() or staging.exists():
        raise FileExistsError("Preserving existing checkpoint/partial output")
    was_training = policy.model.training
    set_training(policy, False)
    try:
        # Reference output in eval mode; reloaders must reproduce it.
        with torch.no_grad():
            _, prediction = action_forward(policy, reference_batch)
            reference = prediction.float().cpu()
        save_policy(policy, staging, policy_metadata)
        torch.save(reference, staging / "reference_prediction.pt")
        numpy_rng = np.random.get_state()
        state = dict(state, python_rng=random.getstate(),
                     numpy_rng=[numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]])
        (staging / "training_state.json").write_text(json.dumps(state, indent=2) + "\n")
        # RNG and optimizer state, not only weights: resume continues the next
        # shuffled sample with the existing FP32 AdamW moments.
        torch.save({"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all()}, staging / "optimizer_rng.pt")
        hashes = {item.name: sha256_file(item) for item in staging.iterdir() if item.is_file()}
        (staging / "COMPLETE.json").write_text(json.dumps({"schema_version": 1, "files": hashes}, indent=2) + "\n")
        # Atomic publish of the finished checkpoint.
        staging.rename(destination)
    finally:
        set_training(policy, was_training)
    return destination


def restore_optimizer_and_rng(optimizer, checkpoint, state, trainable_names):
    """Restore AdamW state and all RNGs so a resumed run continues bit-for-bit."""
    import numpy as np
    import torch

    # Optimizer state is matched to parameters by position, so the order must be identical.
    if state["trainable_names"] != trainable_names:
        raise ValueError("Trainable parameter ordering differs; refusing optimizer-state mismatch")
    saved = torch.load(Path(checkpoint) / "optimizer_rng.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"])
    torch.cuda.set_rng_state_all(saved["cuda_rng"])
    py = state["python_rng"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    nr = state["numpy_rng"]
    np.random.set_state((nr[0], np.asarray(nr[1], dtype=np.uint32), nr[2], nr[3], nr[4]))


def prune_checkpoints(parent, keep):
    """Never follows symlinks or touches source weights, another run, or partials.

    Deletes completed ``step-*`` checkpoints of *this* run except those in ``keep``
    (the trainer keeps the best-validation and the latest checkpoint).
    """
    parent = Path(parent).resolve()
    keep = {Path(item).resolve() for item in keep if item is not None}
    removed = []
    for candidate in parent.iterdir():
        if candidate.is_symlink() or not re.fullmatch(r"step-\d{6}", candidate.name):
            continue
        resolved = candidate.resolve()
        if resolved.parent != parent or resolved in keep or not (resolved / "COMPLETE.json").is_file():
            continue
        # parent is this invocation's newly created checkpoint directory. The
        # exact absolute target is validated immediately before recursive removal.
        shutil.rmtree(resolved)
        removed.append(str(resolved))
    return removed
