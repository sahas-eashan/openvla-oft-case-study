"""Full-dataset LoRA with validation selection and resumable, bounded execution.

Without --train this prints a CPU-only plan. No long job starts implicitly.

This is the core training loop shared by every arm.  It is data-agnostic: the
dataset class (``DrawerSamples``), the plan (``training_plan``) and the
validation function (``validate``) are module attributes that wrappers replace.
finetune_goal_lora.py swaps in the ten-task Goal versions; the QLoRA / QPiSSA
wrappers additionally swap the policy loader and optimizer.

One run = one ``outputs/lora-training/<run-id>/`` folder with config.json,
steps.jsonl (one line per optimizer update), validation.jsonl, resources.jsonl,
checkpoints/step-NNNNNN/ (best + latest kept) and result.json.

Loop outline:
  verify source checksums -> load policy -> (fresh LoRA | resume) ->
  validate step 0 -> repeat { accumulate 8 microbatches -> clip -> AdamW ->
  validate/checkpoint every N steps and at epoch ends } -> integrity checks ->
  reload the selected checkpoint and reproduce its reference prediction.
"""
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/openvla-oft"))
from drawer_data import DrawerSamples, SOURCE_KEY, sha256_file
from full_training_utils import ShuffledCursor, WeightedMean, improved, optimization_signature, training_plan
from training_checkpoints import atomic_json, check_disk, prune_checkpoints, restore_optimizer_and_rng, save_training_checkpoint, verify_checkpoint
from train_lora import ResourceSampler, git_revision, gpu_preflight, gradient_audit, tensor_digest


def validate(policy, dataset, collator, stop_requested):
    """Single-task validation L1 over all windows (replaced by the Goal macro-task version)."""
    import torch
    from lora_policy import action_forward, set_training

    was_training = policy.model.training
    set_training(policy, False)
    average, per_episode = WeightedMean(), {}
    began = time.monotonic()
    try:
        with torch.no_grad():
            for index in range(len(dataset)):
                if stop_requested():
                    return None  # Never select a model using a partial validation pass.
                loss, prediction = action_forward(policy, collator([dataset[index]]))
                value = float(loss)
                average.add(value)
                eid = dataset.index[index][0]
                per_episode.setdefault(eid, WeightedMean()).add(value)
                del loss, prediction
                if average.count % 100 == 0:
                    print(f"Validation progress: {average.count}/{len(dataset)} windows", flush=True)
        expected_episodes = 5 if os.environ.get("VLA_TASK_DATASET") == "bowl" else 4
        if average.count != len(dataset) or len(per_episode) != expected_episodes:
            raise RuntimeError(f"Validation did not cover all {expected_episodes} held-out validation demonstrations")
        return {"mean_l1": average.value, "samples": average.count,
                "per_episode": {eid: {"samples": meter.count, "mean_l1": meter.value} for eid, meter in per_episode.items()},
                "wall_seconds": time.monotonic() - began, "selection_split": "validation", "complete": True}
    finally:
        set_training(policy, was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/lora-drawer.json")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--train", action="store_true", help="Explicitly start the configured training budget")
    action.add_argument("--dry-run", action="store_true", help="CPU-only plan; this is also the default")
    parser.add_argument("--resume", type=Path, help="Complete full-training checkpoint, not a smoke checkpoint")
    parser.add_argument("--max-steps", type=int, help="Total optimizer-step cap, including previously completed steps")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    plan = training_plan(ROOT, cfg)
    if not args.train:
        print(json.dumps({"config": cfg, "plan": plan,
                          "resume_requested": str(args.resume) if args.resume else None,
                          "message": "No GPU/model loaded. Add --train to run this budget."}, indent=2))
        return

    # ---- Resume safety: the checkpoint must belong to the same experiment. ----
    resume_state = verify_checkpoint(args.resume) if args.resume else None
    if resume_state:
        if resume_state["signature"] != optimization_signature(cfg):
            raise ValueError("Resume config changes optimization/data/validation settings; use the original config")
        if resume_state["split_sha256"] != cfg["split_sha256"]:
            raise ValueError("Resume split mismatch")
        if resume_state["optimizer_step"] >= plan["planned_optimizer_steps"]:
            raise ValueError("Checkpoint already reached this budget; extend --max-steps/--epochs to continue")
    check_disk(ROOT, cfg["min_free_disk_gib"])
    preflight = gpu_preflight()
    # Project-wide lock: at most one training/inference job at a time.
    import fcntl
    (ROOT / ".runtime").mkdir(exist_ok=True)
    lock = (ROOT / ".runtime/inference.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
    output = ROOT / "outputs/lora-training" / run_id
    output.mkdir(parents=True)
    checkpoint_root = output / "checkpoints"
    checkpoint_root.mkdir()
    report = {"run_id": run_id, "status": "running", "config": cfg, "plan": plan,
              "code_revision": git_revision(ROOT), "gpu_preflight": preflight,
              "resume_from": str(args.resume.resolve()) if args.resume else None,
              "task_success_measured": False, "test_samples_accessed": 0,
              "training": [], "validation": [], "checkpoints": [], "pruned_checkpoints": []}
    atomic_json(output / "config.json", cfg)
    sampler = ResourceSampler(output / "resources.jsonl")
    sampler.worker.start()
    began = time.monotonic()
    stop = {"signal": None, "count": 0}

    # First Ctrl-C/SIGTERM: finish the current optimizer step, checkpoint, exit cleanly.
    # Second one: abort immediately (the last complete checkpoint remains valid).
    def on_signal(number, frame):
        stop["count"] += 1
        stop["signal"] = signal.Signals(number).name
        if stop["count"] > 1:
            raise KeyboardInterrupt("Second interrupt; retain the last complete checkpoint")
        print("Graceful stop requested: finish the current optimizer boundary and checkpoint. Interrupt again to abort.", flush=True)

    previous_handlers = {number: signal.signal(number, on_signal) for number in (signal.SIGINT, signal.SIGTERM)}

    def should_stop():
        # Also stops at the per-run wall-clock cap (48 h for Goal); the run is then resumed.
        return stop["signal"] is not None or time.monotonic() - began >= cfg["max_seconds"]

    print(f"Full-training run directory: {output}", flush=True)
    try:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        import numpy as np
        import torch
        from lora_policy import action_forward, add_fresh_lora, load_policy, named_trainables, set_training
        from prismatic.util.data_utils import PaddedCollatorForActionPrediction

        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])

        # ---- Provenance: source weights and normalization must match pinned hashes. ----
        source = ROOT / "checkpoints/spatial-baseline"
        source_manifest = json.loads((source / "baseline_manifest.json").read_text())
        report["baseline"] = {key: source_manifest[key] for key in ("repo_id", "revision")}
        sampler.phase = "verify_source"
        for entry in source_manifest["files"]:
            if entry["name"].endswith((".pt", ".safetensors")) or entry["name"] == "dataset_statistics.json":
                if sha256_file(source / entry["name"]) != entry["sha256"]:
                    raise ValueError(f"Source checksum mismatch: {entry['name']}")
        stats_hash = sha256_file(source / "dataset_statistics.json")
        report["source_normalization_sha256"] = stats_hash
        report["split_sha256"] = cfg["split_sha256"]
        report["upstream_revision"] = git_revision(ROOT / "src/openvla-oft")
        if resume_state and resume_state["source_normalization_sha256"] != stats_hash:
            raise ValueError("Resume source-normalization mismatch")
        # Check again after CPU verification, before allocating GPU memory.
        gpu_preflight()

        # ---- Model and data. ----
        sampler.phase = "load"
        policy = load_policy(ROOT, adapter_dir=args.resume)
        report["initialization"] = policy.load_report
        dataset = DrawerSamples(ROOT, policy.processor, split="train", cache_episodes=cfg["train_cache_episodes"])
        validation = DrawerSamples(ROOT, policy.processor, split="validation", cache_episodes=4)
        collator = PaddedCollatorForActionPrediction(policy.processor.tokenizer.model_max_length,
                                                    policy.processor.tokenizer.pad_token_id, padding_side="right")
        # Fixed batch used for the zero-adapter check and the reload reference prediction.
        reference_batch = collator([dataset[0]])
        if args.resume:
            # Resume the saved adapters; do NOT inject fresh adapters over them.
            for name, parameter in policy.model.named_parameters():
                parameter.requires_grad_("lora_" in name)
            if cfg["gradient_checkpointing"]:
                policy.model.get_base_model().language_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            # Fresh LoRA starts with B = 0, so predictions must be unchanged.
            set_training(policy, False)
            with torch.no_grad():
                _, predicted = action_forward(policy, reference_batch)
                initial_prediction = predicted.float().cpu()
            add_fresh_lora(policy, cfg["rank"], cfg["gradient_checkpointing"])
            set_training(policy, False)
            with torch.no_grad():
                _, predicted = action_forward(policy, reference_batch)
                difference = float((initial_prediction - predicted.float().cpu()).abs().max())
            if difference > 0.001:
                raise RuntimeError("Fresh adapters changed initial source-policy predictions")
            report["zero_adapter_max_abs_difference"] = difference
            del predicted
        trainables = named_trainables(policy)
        trainable_names = [name for name, _ in trainables]
        report["trainable_parameters"] = {group: sum(p.numel() for name, p in trainables if name.startswith(group + "."))
                                          for group in ("adapters", "action_head", "proprio")}
        # Plain FP32 AdamW over adapters + action head + proprio projector.
        optimizer = torch.optim.AdamW([p for _, p in trainables], lr=cfg["learning_rate"],
                                     weight_decay=cfg["weight_decay"], foreach=False)
        report["optimizer_defaults"] = optimizer.defaults
        cursor = ShuffledCursor(**resume_state["cursor"]) if resume_state else ShuffledCursor(len(dataset), cfg["seed"])
        if cursor.size != len(dataset) or cursor.seed != cfg["seed"]:
            raise ValueError("Resume sampler size/seed mismatch")
        step = resume_state["optimizer_step"] if resume_state else 0
        best_score = resume_state["best_validation_l1"] if resume_state else None
        best_path = Path(resume_state["best_checkpoint"]) if resume_state and resume_state["best_checkpoint"] else None
        if best_path is not None:
            verify_checkpoint(best_path)
        if resume_state:
            restore_optimizer_and_rng(optimizer, args.resume, resume_state, trainable_names)
            report["optimizer_and_rng_restored"] = True
            # Every AdamW moment must report the same step count as the checkpoint.
            moment_steps = [int(value["step"].item()) for value in optimizer.state.values() if "step" in value]
            if step and (not moment_steps or set(moment_steps) != {step}):
                raise RuntimeError("Restored AdamW moments do not match the saved optimizer step")
            report["restored_optimizer_state"] = {"tensors_with_moments": len(moment_steps),
                                                   "step_counts": sorted(set(moment_steps)),
                                                   "next_sample_cursor": cursor.state_dict()}
        optimizer.zero_grad(set_to_none=True)
        sampler.phase = "integrity_before"
        frozen_before = tensor_digest((name, p) for name, p in policy.model.named_parameters() if not p.requires_grad)
        trainable_before = tensor_digest(trainables)
        initial_step = step
        seen_episodes = set()
        last_saved_step, latest_path = -1, None

        def persist(score):
            """Checkpoint the current step; track best (lowest validation L1) and latest."""
            nonlocal best_score, best_path, last_saved_step, latest_path
            if step == last_saved_step:
                return
            sampler.phase = "save"
            check_disk(ROOT, cfg["min_free_disk_gib"])
            candidate = checkpoint_root / f"step-{step:06d}"
            is_best = score is not None and improved(score["mean_l1"], best_score)
            next_best_score = score["mean_l1"] if is_best else best_score
            next_best_path = candidate if is_best else best_path
            state = {"schema_version": 1, "optimizer_step": step, "cursor": cursor.state_dict(),
                     "signature": optimization_signature(cfg), "source_normalization_sha256": stats_hash,
                     "split_sha256": cfg["split_sha256"], "trainable_names": trainable_names,
                     "best_validation_l1": next_best_score,
                     "best_checkpoint": str(next_best_path) if next_best_path else None,
                     "validation": score}
            metadata = {"source_checkpoint": str(source), "source_repo": source_manifest["repo_id"],
                        "source_revision": source_manifest["revision"], "source_normalization_key": SOURCE_KEY,
                        "source_normalization_sha256": stats_hash, "split_sha256": cfg["split_sha256"],
                        "config": cfg, "code_revision": report["code_revision"],
                        "scope": cfg["purpose"], "optimizer_step": step, "task_success_measured": False}
            save_start = time.monotonic()
            saved = save_training_checkpoint(checkpoint_root, step, policy, optimizer, reference_batch, state, metadata)
            best_score, best_path = next_best_score, next_best_path
            latest_path, last_saved_step = saved, step
            atomic_json(output / "latest.json", {"checkpoint": str(saved), "optimizer_step": step})
            atomic_json(output / "best.json", {"checkpoint": str(best_path) if best_path else None,
                                              "validation_l1": best_score, "metric": "validation action L1"})
            report["checkpoints"].append({"step": step, "path": str(saved), "selected_best": is_best,
                                          "save_seconds": time.monotonic() - save_start})
            removed = prune_checkpoints(checkpoint_root, [latest_path, best_path])
            report["pruned_checkpoints"].extend(removed)
            if removed:
                print(f"Removed {len(removed)} superseded checkpoints from this run; best/latest retained.", flush=True)
            report.update(best_checkpoint=str(best_path) if best_path else None,
                          best_validation_l1=best_score, latest_checkpoint=str(latest_path))
            atomic_json(output / "result.json", report)

        def evaluate_and_save():
            sampler.phase = "validation"
            print(f"Validating step {step} on all {len(validation)} windows from four validation demonstrations...", flush=True)
            metric = validate(policy, validation, collator, should_stop)
            if metric is not None:
                metric["optimizer_step"] = step
                report["validation"].append(metric)
                with (output / "validation.jsonl").open("a") as stream:
                    stream.write(json.dumps(metric) + "\n")
                print(json.dumps({"optimizer_step": step, "validation_l1": metric["mean_l1"],
                                  "validation_samples": metric["samples"]}), flush=True)
            persist(metric)

        if not resume_state:
            evaluate_and_save()  # Include the unadapted policy in checkpoint selection.

        # ---- Main optimization loop. ----
        set_training(policy, True)
        with (output / "steps.jsonl").open("x") as stream:
            while step < plan["planned_optimizer_steps"] and not should_stop():
                group = cursor.peek(cfg["gradient_accumulation"], cfg["epochs"])
                if not group:
                    break
                sampler.phase = "train"
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                step_start = time.monotonic()
                meter = WeightedMean()
                sample_keys = []
                # Gradient accumulation with microbatch 1 (effective batch = len(group) = 8).
                for index in group:
                    batch = collator([dataset[index]])
                    loss, prediction = action_forward(policy, batch)
                    meter.add(float(loss.detach()))
                    # Includes the final short group: normalize by ACTUAL count.
                    (loss / len(group)).backward()
                    eid, timestep = dataset.index[index]
                    sample_keys.append({"episode_id": eid, "timestep": timestep})
                    seen_episodes.add(eid)
                    del loss, prediction
                if step == initial_step:
                    report["gradient_audit"] = gradient_audit(policy, trainables)
                gradient_norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainables], cfg["max_grad_norm"],
                                                               error_if_nonfinite=True, foreach=False)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                # Advance the cursor only after a successful update (keeps resume exact).
                cursor.advance(len(group))
                step += 1
                torch.cuda.synchronize()
                row = {"optimizer_step": step, "epoch": cursor.epoch + 1, "position": cursor.position,
                       "samples_seen_total": cursor.samples_seen, "microbatches": len(group), "mean_l1": meter.value,
                       "grad_norm_before_clip": float(gradient_norm), "wall_seconds": time.monotonic() - step_start,
                       "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                       "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2, "samples": sample_keys}
                report["training"].append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(json.dumps({key: value for key, value in row.items() if key != "samples"}), flush=True)
                epoch_end = cursor.position == cursor.size
                if epoch_end or step % cfg["validation_every"] == 0 or step % cfg["save_every"] == 0:
                    evaluate_and_save()
        # Always end with a validated checkpoint of the final step.
        if step != last_saved_step:
            evaluate_and_save()
        termination_status = ("stopped_by_signal" if stop["signal"] else
                              "completed_configured_budget" if step >= plan["planned_optimizer_steps"] else
                              "stopped_time_budget")
        report["optimizer_steps_completed_this_run"] = step - initial_step
        report["optimizer_step_total"] = step
        report["cursor"] = cursor.state_dict()
        report["training_episode_ids_seen_this_run"] = sorted(seen_episodes)
        report["training_loop_seconds"] = sum(row["wall_seconds"] for row in report["training"])
        report["training_examples_per_second"] = (sum(row["microbatches"] for row in report["training"]) /
                                                    report["training_loop_seconds"]) if report["training"] else None
        report["peak_training_allocated_mib"] = max((row["peak_allocated_mib"] for row in report["training"]), default=None)
        report["peak_training_reserved_mib"] = max((row["peak_reserved_mib"] for row in report["training"]), default=None)

        # ---- Integrity: frozen backbone untouched, trainables actually changed. ----
        sampler.phase = "integrity_after"
        report["frozen_weights_unchanged"] = frozen_before == tensor_digest(
            (name, p) for name, p in policy.model.named_parameters() if not p.requires_grad)
        report["trainable_weights_changed"] = trainable_before != tensor_digest(trainables)
        if not report["frozen_weights_unchanged"] or (step > initial_step and not report["trainable_weights_changed"]):
            raise RuntimeError("Parameter-integrity verification failed")
        if sha256_file(source / "dataset_statistics.json") != stats_hash:
            raise RuntimeError("Source normalization changed")

        # ---- Fresh reload of the selected checkpoint must reproduce its saved prediction. ----
        # Release all optimizer/model references before loading the selected policy.
        selected = best_path or latest_path
        del optimizer, trainables, policy
        gc.collect()
        torch.cuda.empty_cache()
        sampler.phase = "reload"
        verify_checkpoint(selected)
        policy = load_policy(ROOT, adapter_dir=selected)
        set_training(policy, False)
        with torch.no_grad():
            _, predicted = action_forward(policy, reference_batch)
            actual = predicted.float().cpu()
        expected = torch.load(selected / "reference_prediction.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.001)
        report["best_reload_max_abs_difference"] = float((actual - expected).abs().max())
        report["reload_verified_checkpoint"] = str(selected)
        report["status"] = termination_status
        report["completed_all_configured_epochs"] = cursor.samples_seen >= cfg["epochs"] * cursor.size
    except BaseException as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        sampler.stop_event.set()
        sampler.worker.join(timeout=5)
        report["resource_summary"] = sampler.summary()
        report["total_wall_seconds"] = time.monotonic() - began
        report["single_gpu_job_wall_hours"] = report["total_wall_seconds"] / 3600
        atomic_json(output / "result.json", report)
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)
        lock.close()
        print(f"Report: {output / 'result.json'} (status={report['status']})", flush=True)


if __name__ == "__main__":
    main()
