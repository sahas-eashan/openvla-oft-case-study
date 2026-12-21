"""Episode data, deterministic splits and the source action/proprio normalization.

This is the lowest layer of the shared OpenVLA-OFT training pipeline.  It was
first written for single-task experiments (the "drawer" and "bowl" tasks, hence
the file name); the ten-task LIBERO-Goal pipeline reuses it unchanged and only
swaps in a multi-task subclass (``finetune_goal_lora.GoalSamples``).

What lives here:
  * ``sha256_file`` - checksums used everywhere for provenance checks.
  * ``standardize_actions`` / ``normalize`` - the exact OFT action/proprio
    transforms, using the *source* (LIBERO-Spatial) statistics shipped with the
    pretrained checkpoint.  We deliberately never recompute statistics on the
    target data, so the action head keeps its original output scale.
  * ``DrawerSamples`` - a map-style dataset that turns cached episodes into
    OFT training samples (2 RGB views + proprio + an 8-step action chunk).
"""
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

# Single-task selector kept for the legacy experiments; the Goal wrapper sets it
# to "bowl" only to reuse the bowl code paths, then overrides task/split logic.
DATASET_NAME = os.environ.get("VLA_TASK_DATASET", "drawer")
TASK = "put the bowl on the plate" if DATASET_NAME == "bowl" else "open the middle drawer of the cabinet"

# Normalization key inside dataset_statistics.json of the pretrained Spatial policy.
SOURCE_KEY = "libero_spatial_no_noops"
# Pinned Hugging Face revision of openvla/modified_libero_rlds.
DATA_REVISION = "6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551"
# OFT predicts a chunk of 8 future 7-D actions per forward pass.
CHUNK = 8


def sha256_file(path):
    """Streamed SHA-256 of a file (8 MiB blocks, so large weights fit in memory)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def episode_id(arrays):
    """Content identity, independent of TFDS iteration/shard order or filename."""
    # Hash the instruction plus every array's dtype, shape and bytes. Splits are
    # defined on these IDs, so they stay stable even if TFDS reorders episodes.
    digest = hashlib.sha256(TASK.encode())
    for key, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        digest.update(json.dumps([key, value.dtype.str, list(value.shape)]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def assign_splits(ids, seed=7):
    """Deterministic whole-episode train/validation/test split (single-task experiments)."""
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate episode content; resolve before defining splits")
    expected = 49 if DATASET_NAME == "bowl" else 43
    if len(ids) != expected:
        raise ValueError(f"Expected the verified {expected} demonstrations, got {len(ids)}")
    # Sorting by a seeded hash is a reproducible "shuffle" that needs no RNG state.
    ordered = sorted(ids, key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest())
    if DATASET_NAME == "bowl":
        return {"train": ordered[:39], "validation": ordered[39:44], "test": ordered[44:]}
    return {"train": ordered[:34], "validation": ordered[34:38], "test": ordered[38:]}


def standardize_actions(raw):
    """Exactly the pinned LIBERO transform: [-1,+1] gripper -> [1,0]."""
    result = np.array(raw, dtype=np.float32, copy=True)
    if result.ndim != 2 or result.shape[1] != 7 or not np.isfinite(result).all():
        raise ValueError("Expected finite [T,7] LIBERO actions")
    # Actions are [dx, dy, dz, droll, dpitch, dyaw, gripper]; only the gripper is remapped.
    result[:, -1] = 1 - np.clip(result[:, -1], 0, 1)
    return result


def normalize(values, stats):
    """Pinned OFT bounds_q99 transform; never computes target/test statistics."""
    # Maps [q01, q99] of the *source* dataset to [-1, 1] and clips outliers.
    values = np.asarray(values, dtype=np.float32)
    low, high = np.asarray(stats["q01"], np.float32), np.asarray(stats["q99"], np.float32)
    if values.shape[-1] != len(low) or not np.isfinite(values).all():
        raise ValueError("Invalid normalization input shape or nonfinite values")
    # Masked dimensions (e.g. the gripper) pass through un-normalized.
    mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    result = np.where(mask, np.clip(2 * (values - low) / (high - low + 1e-8) - 1, -1, 1), values)
    # Dimensions that never varied in the source data carry no information -> 0.
    constant = np.asarray(stats["min"]) == np.asarray(stats["max"])
    return np.where(constant, 0, result).astype(np.float32)


class DrawerSamples:
    """Map-style dataset: complete future chunks, no boundary crossing/padding.

    A bounded LRU caches decoded episodes (one by default). All preprocessing is CPU-side and
    uses the existing inference image path (deterministic 90%-area center crop).

    Each index is one (episode, timestep) "window": the observation at ``step`` and
    the 8 actions ``step .. step+7``.  Windows never run past the episode end, so an
    episode of T steps yields T - 7 samples.
    """

    def __init__(self, root, processor, split="train", cache_episodes=1):
        # Imported lazily so CPU-only tools can import this module without the OFT stack.
        from prismatic.models.backbones.llm.prompting import PurePromptBuilder
        from prismatic.vla.action_tokenizer import ActionTokenizer
        from prismatic.vla.datasets.datasets import RLDSBatchTransform
        from experiments.robot.openvla_utils import prepare_images_for_vla
        from types import SimpleNamespace

        self.root = Path(root)
        manifest_name = "bowl_split.json" if DATASET_NAME == "bowl" else "drawer_split.json"
        data_name = "bowl" if DATASET_NAME == "bowl" else "drawer"
        self.data_name = data_name
        self.manifest = json.loads((self.root / "manifests" / manifest_name).read_text())
        if self.manifest["dataset_revision"] != DATA_REVISION or self.manifest["instruction"] != TASK:
            raise ValueError("Wrong dataset revision/task")
        if split not in ("train", "validation", "test") or not 1 <= cache_episodes <= (49 if DATASET_NAME == "bowl" else 43):
            raise ValueError("Invalid split or episode-cache size")
        # Source (Spatial) statistics shipped with the pretrained checkpoint.
        self.stats_path = self.root / "checkpoints/spatial-baseline/dataset_statistics.json"
        self.stats = json.loads(self.stats_path.read_text())[SOURCE_KEY]
        self.entries = {item["id"]: item for item in self.manifest["episodes"]}
        self.index = [(eid, step) for eid in self.manifest["splits"][split]
                      for step in range(self.entries[eid]["steps"] - CHUNK + 1)]
        self.cache_episodes = cache_episodes
        self.cache = OrderedDict()

        def image_transform(pil):
            # Same center crop as evaluation-time inference, then the processor's resize/normalize.
            prepared = prepare_images_for_vla([np.asarray(pil)], SimpleNamespace(center_crop=True))[0]
            return processor.image_processor.apply_transform(prepared)

        # Upstream OFT transform: builds the prompt, tokenizes the action chunk into
        # placeholder action tokens and attaches both camera images and proprio.
        self.transform = RLDSBatchTransform(ActionTokenizer(processor.tokenizer), processor.tokenizer,
                                           image_transform, PurePromptBuilder,
                                           use_wrist_image=True, use_proprio=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        eid, step = self.index[index]
        if eid not in self.cache:
            entry = self.entries[eid]
            path = self.root / "data" / self.data_name / f"{eid}.npz"
            # Every episode file is verified against the split manifest before use.
            if sha256_file(path) != entry["file_sha256"]:
                raise ValueError(f"Episode cache checksum mismatch: {eid}")
            with np.load(path, allow_pickle=False) as archive:
                self.cache[eid] = {key: archive[key] for key in archive.files}
            # LRU eviction keeps CPU RAM bounded.
            while len(self.cache) > self.cache_episodes:
                self.cache.popitem(last=False)
        self.cache.move_to_end(eid)
        arrays = self.cache[eid]
        actions = normalize(standardize_actions(arrays["action"][step:step + CHUNK]), self.stats["action"])
        proprio = normalize(arrays["state"][step:step + 1], self.stats["proprio"])
        sample = self.transform({
            "dataset_name": f"{DATASET_NAME}_source_normalization",
            "action": actions,
            "task": {"language_instruction": TASK.encode()},
            "observation": {"image_primary": arrays["image"][step:step + 1],
                            "image_wrist": arrays["wrist_image"][step:step + 1],
                            "proprio": proprio},
        })
        return sample
