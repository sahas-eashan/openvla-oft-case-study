"""Bounded, real-data LoRA trainer and complete-policy memory/reload smoke test.

No model videos, experiment tracking service, quantization or weight offloading.
Writes to a new outputs/lora/<run-id>; never overwrites the source checkpoint.

Role in this repo: ``main()`` is the original single-task (drawer) smoke test and
is kept for completeness.  The Goal pipeline imports the *helpers* defined here:
``gpu_preflight``, ``ResourceSampler``, ``tensor_digest``, ``gradient_audit``,
``save_policy`` and ``git_revision`` (see finetune_lora.py and
training_checkpoints.py).
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/openvla-oft"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

from drawer_data import SOURCE_KEY, sha256_file


def git_revision(path):
    """Commit hash of a git checkout; recorded in every report for provenance."""
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def gpu_preflight():
    """Refuse to start unless the single shared RTX 3090 is idle (>= 22 GiB free, no other process)."""
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError("This trainer is validated only for the single-GPU university host")
    total, free = [int(value.strip()) for value in rows[0].split(",")]
    pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
    if pids or free < 22 * 1024:
        raise RuntimeError(f"GPU is not idle ({free} MiB free). Arrange access; never stop another user's job.")
    return {"total_mib": total, "free_mib": free, "other_compute_processes": []}


class ResourceSampler:
    """Approximate device-wide measurements, not just Torch allocator memory.

    A background thread polls nvidia-smi and psutil every 0.5 s and appends a JSON
    line to ``resources.jsonl``, tagged with the current training ``phase``.
    """
    def __init__(self, output):
        import psutil
        self.process = psutil.Process()
        self.process.cpu_percent()  # first call primes psutil's CPU counter
        self.output = output
        self.stop_event = threading.Event()
        self.samples = []
        self.phase = "initialization"
        self.worker = threading.Thread(target=self.run, daemon=True)

    def run(self):
        with self.output.open("x") as stream:
            while not self.stop_event.is_set():
                sample = {"time": time.time(), "phase": self.phase,
                          "process_rss_mib": self.process.memory_info().rss / 1024**2,
                          "process_cpu_percent": self.process.cpu_percent()}
                try:
                    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits"], text=True, timeout=3)
                    memory, utilization, power = [float(item.strip()) for item in raw.strip().split(",")]
                    sample.update(device_memory_mib=memory, gpu_utilization_percent=utilization, power_watts=power)
                except (subprocess.SubprocessError, ValueError) as error:
                    sample["sampling_error"] = type(error).__name__
                self.samples.append(sample)
                stream.write(json.dumps(sample) + "\n")
                stream.flush()
                self.stop_event.wait(0.5)

    def summary(self):
        """Max/mean of each measurement, grouped by phase."""
        result = {}
        for phase in sorted({sample["phase"] for sample in self.samples}):
            rows = [sample for sample in self.samples if sample["phase"] == phase]
            result[phase] = {"samples": len(rows)}
            for key in ("device_memory_mib", "gpu_utilization_percent", "process_rss_mib", "process_cpu_percent", "power_watts"):
                values = [sample[key] for sample in rows if key in sample]
                if values:
                    result[phase][key] = {"max": max(values), "mean": sum(values) / len(values)}
        return result


def tensor_digest(named_parameters):
    """Hash ALL parameter bytes in bounded chunks; BF16 is hashed as raw bytes.

    Used before/after training to prove the frozen backbone did not change and the
    trainable tensors did.
    """
    digest = hashlib.sha256()
    for name, parameter in named_parameters:
        digest.update(name.encode())
        raw = parameter.detach().contiguous().view(__import__("torch").uint8).flatten()
        # 16 MiB chunks keep the GPU->CPU copy small even for 7B-parameter models.
        for start in range(0, raw.numel(), 16 * 1024**2):
            digest.update(raw[start:start + 16 * 1024**2].cpu().numpy().tobytes())
    return digest.hexdigest()


def gradient_audit(policy, trainables):
    """After the first backward pass: every trainable group got a finite, nonzero gradient,
    and no frozen parameter accumulated one."""
    import torch
    result = {group: {"tensors_with_gradient": 0, "squared_norm": 0.0, "missing": []}
              for group in ("adapters", "action_head", "proprio")}
    for name, parameter in trainables:
        group = name.split(".")[0]
        if parameter.grad is None:
            result[group]["missing"].append(name)
            continue
        result[group]["tensors_with_gradient"] += 1
        flat = parameter.grad.detach().flatten()
        for start in range(0, flat.numel(), 1024**2):
            chunk = flat[start:start + 1024**2].float()
            if not torch.isfinite(chunk).all():
                raise RuntimeError(f"Nonfinite gradient: {name}")
            result[group]["squared_norm"] += float(chunk.square().sum())
    for group, data in result.items():
        if not data["squared_norm"] > 0:
            raise RuntimeError(f"No nonzero gradient reached {group}")
        # Some adapter tensors may legitimately get no gradient; the head/projector must.
        if group != "adapters" and data["missing"]:
            raise RuntimeError(f"Missing auxiliary gradients: {group}")
    assert all(parameter.grad is None for parameter in policy.model.parameters() if not parameter.requires_grad)
    return result


def save_policy(policy, destination, metadata):
    """Write adapters (safetensors), action head, proprio projector, processor,
    source normalization statistics and a policy.json provenance record."""
    import torch
    destination.mkdir()
    policy.model.save_pretrained(destination, safe_serialization=True, save_embedding_layers=False)
    for name, module in [("action_head", policy.head), ("proprio_projector", policy.proprio)]:
        torch.save({key: value.detach().cpu() for key, value in module.state_dict().items()}, destination / f"{name}.pt")
    policy.processor.save_pretrained(destination)
    stats = (policy.checkpoint / "dataset_statistics.json").read_bytes()
    (destination / "dataset_statistics.json").write_bytes(stats)
    (destination / "policy.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/lora-smoke.json")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    preflight = gpu_preflight()
    if args.preflight:
        print(json.dumps(preflight, indent=2))
        return
    cfg = json.loads(args.config.read_text())
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.no_gradient_checkpointing:
        cfg["gradient_checkpointing"] = False
    if not 1 <= cfg["steps"] <= 200:
        parser.error("Bounded trainer requires 1..200 optimizer steps")
    assert cfg["quantization"] is None and cfg["source_normalization_key"] == SOURCE_KEY
    assert cfg["microbatch_size"] == 1 and cfg["gradient_accumulation"] >= 1
    if not (ROOT / "manifests/drawer_split.json").exists():
        raise RuntimeError("Run python scripts/prepare_drawer_data.py first")
    # One model job per project at a time (shared with inference scripts).
    import fcntl
    (ROOT / ".runtime").mkdir(exist_ok=True)
    lock = (ROOT / ".runtime/inference.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
    output = ROOT / "outputs/lora" / run_id
    output.mkdir(parents=True)
    report = {"run_id": run_id, "status": "running", "scope": "LoRA engineering smoke test; no task success measured",
              "config": cfg, "gpu_preflight": preflight, "code_revision": git_revision(ROOT), "steps": []}
    sampler = ResourceSampler(output / "resources.jsonl")
    sampler.worker.start()
    began = time.monotonic()
    print(f"Run directory: {output}", flush=True)
    try:
        # TensorFlow is only used for data utilities; keep it off the GPU.
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        import torch
        import numpy as np
        from drawer_data import DrawerSamples
        from lora_policy import load_policy, add_fresh_lora, set_training, action_forward, named_trainables
        from prismatic.util.data_utils import PaddedCollatorForActionPrediction

        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        source = ROOT / "checkpoints/spatial-baseline"
        manifest = json.loads((source / "baseline_manifest.json").read_text())
        report["baseline"] = {key: manifest[key] for key in ("repo_id", "revision")}
        # All frozen source weights and auxiliary files must match their pinned hashes.
        sampler.phase = "verify_source"
        for entry in manifest["files"]:
            if entry["name"].endswith((".pt", ".safetensors")) or entry["name"] == "dataset_statistics.json":
                if sha256_file(source / entry["name"]) != entry["sha256"]:
                    raise RuntimeError(f"Source checkpoint checksum mismatch: {entry['name']}")
        report["source_weight_checksums_verified"] = True
        report["source_normalization_sha256"] = sha256_file(source / "dataset_statistics.json")
        report["split_sha256"] = sha256_file(ROOT / "manifests/drawer_split.json")
        report["upstream_revision"] = git_revision(ROOT / "src/openvla-oft")
        sampler.phase = "load"
        policy = load_policy(ROOT)
        report["initialization"] = policy.load_report
        dataset = DrawerSamples(ROOT, policy.processor, split="train")
        collator = PaddedCollatorForActionPrediction(policy.processor.tokenizer.model_max_length,
                                                    policy.processor.tokenizer.pad_token_id, padding_side="right")
        reference_batch = collator([dataset[0]])
        report["training_examples_available"] = len(dataset)
        report["reference_sample"] = {"episode_id": dataset.index[0][0], "step": dataset.index[0][1]}
        report["input_shapes"] = {key: list(value.shape) for key, value in reference_batch.items() if hasattr(value, "shape")}
        set_training(policy, False)
        # Fresh LoRA (B = 0) must not change the policy's predictions.
        sampler.phase = "zero_adapter_check"
        with torch.no_grad():
            _, before = action_forward(policy, reference_batch)
            before = before.float().cpu()
        add_fresh_lora(policy, cfg["rank"], cfg["gradient_checkpointing"])
        set_training(policy, False)
        with torch.no_grad():
            _, after = action_forward(policy, reference_batch)
            after = after.float().cpu()
        report["zero_adapter_max_abs_difference"] = float((before - after).abs().max())
        torch.testing.assert_close(after, before, atol=1e-3, rtol=1e-3)
        trainables = named_trainables(policy)
        report["trainable_parameters"] = {group: sum(p.numel() for name, p in trainables if name.startswith(group + "."))
                                          for group in ("adapters", "action_head", "proprio")}
        report["adapter_target_modules"] = [name for name, module in policy.model.named_modules() if hasattr(module, "lora_A")]
        sampler.phase = "integrity_before"
        frozen_before = tensor_digest((name, p) for name, p in policy.model.named_parameters() if not p.requires_grad)
        trainable_before = tensor_digest(trainables)
        optimizer = torch.optim.AdamW([p for _, p in trainables], lr=cfg["learning_rate"], foreach=False)
        optimizer.zero_grad(set_to_none=True)
        sampler.phase = "train"
        set_training(policy, True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        training_began = time.monotonic()
        with (output / "steps.jsonl").open("x") as step_stream:
            for step in range(cfg["steps"]):
                if time.monotonic() - training_began > cfg["max_seconds"]:
                    raise RuntimeError("Bounded training time budget reached")
                losses = []
                torch.cuda.synchronize()
                step_began = time.monotonic()
                # Gradient accumulation: microbatch 1, loss scaled by 1/accumulation.
                for micro in range(cfg["gradient_accumulation"]):
                    # Diverse real frames within the first training episode for fast bounded diagnostics.
                    step_count = dataset.entries[dataset.index[0][0]]["steps"] - 7
                    sample_index = ((step * cfg["gradient_accumulation"] + micro) * 17) % step_count
                    batch = collator([dataset[sample_index]])
                    loss, prediction = action_forward(policy, batch)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite action loss")
                    losses.append(float(loss.detach()))
                    (loss / cfg["gradient_accumulation"]).backward()
                    del loss, prediction
                if step == 0:
                    report["gradient_audit"] = gradient_audit(policy, trainables)
                torch.nn.utils.clip_grad_norm_([p for _, p in trainables], 1.0, foreach=False)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                row = {"optimizer_step": step + 1, "mean_l1": sum(losses) / len(losses),
                       "wall_seconds": time.monotonic() - step_began,
                       "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                       "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2}
                report["steps"].append(row)
                step_stream.write(json.dumps(row) + "\n")
                step_stream.flush()
                print(json.dumps(row), flush=True)
        report["training_seconds"] = time.monotonic() - training_began
        report["examples_per_second"] = cfg["steps"] * cfg["gradient_accumulation"] / report["training_seconds"]
        report["training_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
        report["training_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2
        sampler.phase = "integrity_after"
        report["frozen_weights_unchanged"] = frozen_before == tensor_digest(
            (name, p) for name, p in policy.model.named_parameters() if not p.requires_grad)
        report["trainable_weights_changed"] = trainable_before != tensor_digest(trainables)
        assert report["frozen_weights_unchanged"] and report["trainable_weights_changed"]
        assert report["source_normalization_sha256"] == sha256_file(source / "dataset_statistics.json")
        set_training(policy, False)
        with torch.no_grad():
            _, prediction = action_forward(policy, reference_batch)
            expected = prediction.float().cpu()
        sampler.phase = "save"
        save_began = time.monotonic()
        save_policy(policy, output / "checkpoint", {
            "source_checkpoint": str(source), "source_repo": manifest["repo_id"], "source_revision": manifest["revision"],
            "source_normalization_key": SOURCE_KEY, "source_normalization_sha256": report["source_normalization_sha256"],
            "split_sha256": report["split_sha256"], "config": cfg, "code_revision": report["code_revision"],
            "scope": "SMOKE TEST ONLY, not a selected task-adapted checkpoint; optimizer resumption not provided"})
        report["save_seconds"] = time.monotonic() - save_began
        # Release the entire original model and optimizer: reload is a fresh policy,
        # not an in-place state-dict assignment into an already loaded backbone.
        del prediction, optimizer, trainables, policy
        gc.collect()
        torch.cuda.empty_cache()
        sampler.phase = "reload"
        reload_began = time.monotonic()
        policy = load_policy(ROOT, adapter_dir=output / "checkpoint")
        set_training(policy, False)
        with torch.no_grad():
            _, prediction = action_forward(policy, reference_batch)
            actual = prediction.float().cpu()
        report["reload_max_abs_difference"] = float((expected - actual).abs().max())
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
        report["reload_seconds"] = time.monotonic() - reload_began
        report["status"] = "passed"
        report["task_success_measured"] = False
    except BaseException as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        sampler.stop_event.set()
        sampler.worker.join(timeout=5)
        report["resource_summary"] = sampler.summary()
        report["total_wall_seconds"] = time.monotonic() - began
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        lock.close()
        print(f"Report: {output / 'result.json'} (status={report['status']})", flush=True)


if __name__ == "__main__":
    main()
