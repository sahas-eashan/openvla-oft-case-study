"""CPU-only control logic for reproducible, bounded multi-episode training.

Pure-Python helpers used by finetune_lora.py (no GPU, no model):
  * ``validate_config``        - rejects configs outside the verified recipe
                                 (e.g. accidentally enabling quantization).
  * ``optimization_signature`` - which config fields must match on resume.
  * ``training_plan``          - split sizes and planned optimizer steps.
  * ``ShuffledCursor``         - restartable epoch-wise shuffling.
  * ``improved`` / ``WeightedMean`` - checkpoint selection and metric averaging.

The Goal wrapper (finetune_goal_lora.py) replaces ``training_plan`` with a
ten-task version but reuses everything else.
"""
import json
import math
import os
from pathlib import Path
import random

from drawer_data import DATA_REVISION, SOURCE_KEY, TASK, CHUNK, sha256_file


def split_summary(manifest):
    """Check a single-task split manifest for leakage and count windows per split."""
    if manifest["dataset_revision"] != DATA_REVISION or manifest["instruction"] != TASK:
        raise ValueError("Unexpected drawer dataset/task")
    entries = {entry["id"]: entry for entry in manifest["episodes"]}
    total = 49 if os.environ.get("VLA_TASK_DATASET") == "bowl" else 43
    expected = (39, 5, 5) if total == 49 else (34, 4, 5)
    if len(entries) != total or len(manifest["episodes"]) != total:
        raise ValueError(f"Expected {total} unique demonstration identities")
    seen, result = set(), {}
    for split, expected_count in zip(("train", "validation", "test"), expected):
        ids = manifest["splits"][split]
        if len(ids) != expected_count or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid {split} episode count/duplicates")
        if seen.intersection(ids) or not set(ids).issubset(entries):
            raise ValueError("Split leakage or unknown episode identity")
        seen.update(ids)
        if any(entries[eid]["steps"] < CHUNK for eid in ids):
            raise ValueError("Episode too short for a complete action chunk")
        result[split] = {"episodes": len(ids), "samples": sum(entries[eid]["steps"] - CHUNK + 1 for eid in ids)}
    return result


def validate_config(config):
    """Enforce the verified BF16-LoRA recipe and sane numeric bounds."""
    # These values define the experiment; any deviation needs a new, separately verified trainer.
    fixed = {"microbatch_size": 1, "source_normalization_key": SOURCE_KEY,
             "frozen_weights": "bfloat16", "trainable_weights_and_optimizer_states": "float32",
             "autocast": "bfloat16", "quantization": None, "image_augmentation": False}
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f"This verified implementation requires {key}={value!r}")
    for key, upper in (("epochs", 100), ("gradient_accumulation", 64), ("rank", 128),
                       ("validation_every", 10000), ("save_every", 10000), ("max_seconds", 86400),
                       ("train_cache_episodes", 34)):
        if type(config.get(key)) is not int or not 1 <= config[key] <= upper:
            raise ValueError(f"{key} must be an integer in 1..{upper}")
    if config.get("max_steps") is not None and (type(config["max_steps"]) is not int or not 1 <= config["max_steps"] <= 100000):
        raise ValueError("max_steps must be null or an integer in 1..100000")
    if not 0 < config["learning_rate"] <= 0.001 or not 0 < config["max_grad_norm"] <= 100:
        raise ValueError("Invalid learning rate/gradient clipping bound")
    if not 0 <= config["weight_decay"] <= 1 or not 4 <= config["min_free_disk_gib"] <= 100:
        raise ValueError("Invalid weight decay/disk reserve")
    if type(config["seed"]) is not int or type(config["gradient_checkpointing"]) is not bool:
        raise ValueError("Invalid seed/checkpointing flag")


def optimization_signature(config):
    """Config fields that must be identical between a run and its resumption."""
    # These budget fields may be extended on resume. Optimization, data ordering,
    # precision and validation cadence must not silently change.
    excluded = {"purpose", "epochs", "max_steps", "max_seconds", "min_free_disk_gib"}
    return {key: value for key, value in config.items() if key not in excluded}


def training_plan(root, config):
    """Single-task plan (overridden by finetune_goal_lora.plan for the Goal suite)."""
    validate_config(config)
    root = Path(root)
    manifest_path = root / "manifests" / ("bowl_split.json" if os.environ.get("VLA_TASK_DATASET") == "bowl" else "drawer_split.json")
    if sha256_file(manifest_path) != config["split_sha256"]:
        raise ValueError("Committed episode split checksum does not match the training configuration")
    splits = split_summary(json.loads(manifest_path.read_text()))
    per_epoch = math.ceil(splits["train"]["samples"] / config["gradient_accumulation"])
    total_steps = config["epochs"] * per_epoch
    if config["max_steps"] is not None:
        total_steps = min(total_steps, config["max_steps"])
    return {"splits": splits, "optimizer_steps_per_epoch": per_epoch, "planned_optimizer_steps": total_steps,
            "effective_batch_size": config["gradient_accumulation"],
            "final_partial_batch": "Use actual microbatch count for loss scaling; do not drop samples",
            "selection_metric": "Sample-weighted L1 over all validation windows, NOT rollout success",
            "test_data_used": False, "gpu_execution": False}


class ShuffledCursor:
    """One permutation of ALL windows per epoch, with restartable next-sample state.

    The permutation of epoch e is a pure function of (seed, e), so a resumed run
    only needs {size, seed, epoch, position} to continue with exactly the same
    sample order as an uninterrupted run.
    """
    def __init__(self, size, seed, epoch=0, position=0):
        if size < 1 or epoch < 0 or not 0 <= position <= size:
            raise ValueError("Invalid sampler state")
        self.size, self.seed, self.epoch, self.position = size, seed, epoch, position
        self._epoch, self._order = None, None

    def peek(self, accumulation, epochs):
        """Indices for the next optimizer step (without consuming them); [] when done."""
        if accumulation < 1:
            raise ValueError("Accumulation must be positive")
        if self.position == self.size:
            self.epoch += 1
            self.position = 0
        if self.epoch >= epochs:
            return []
        if self._epoch != self.epoch:
            self._order = list(range(self.size))
            random.Random(f"oft-drawer:{self.seed}:{self.epoch}").shuffle(self._order)
            self._epoch = self.epoch
        # The last group of an epoch may be shorter than `accumulation`; it is not dropped.
        return self._order[self.position:min(self.position + accumulation, self.size)]

    def advance(self, count):
        """Consume ``count`` samples after the optimizer step succeeded."""
        if count < 1 or self.position + count > self.size:
            raise ValueError("Sampler advance crosses an epoch boundary")
        self.position += count

    def state_dict(self):
        return {"size": self.size, "seed": self.seed, "epoch": self.epoch, "position": self.position}

    @property
    def samples_seen(self):
        return self.epoch * self.size + self.position


def improved(score, previous):
    """Strictly lower validation L1 wins; ties keep the earlier checkpoint."""
    if not math.isfinite(score):
        raise ValueError("Cannot select a checkpoint using nonfinite validation loss")
    return previous is None or score < previous


class WeightedMean:
    """Running mean that refuses NaN/inf and empty averages."""
    def __init__(self):
        self.total, self.count = 0.0, 0

    def add(self, mean, count=1):
        if count < 1 or not math.isfinite(mean):
            raise ValueError("Invalid metric sample")
        self.total += mean * count
        self.count += count

    @property
    def value(self):
        if not self.count:
            raise ValueError("Cannot average an empty validation set")
        return self.total / self.count
