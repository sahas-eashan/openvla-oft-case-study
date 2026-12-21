"""Single-task live LIBERO pilot with optional rollout recording.

Closed-loop rollout of one LIBERO task in the MuJoCo simulator:
  reset to a fixed initial state -> 10 settling (no-op) steps -> repeat
  { if the action queue is empty: query the policy for an 8-action chunk
    (two 224x224 camera views + proprio + instruction) -> execute the next
    action } until LIBERO reports success or the horizon (300 steps for Goal).

Policies:
  * no ``--adapter-checkpoint``: the original Spatial OFT policy (baseline);
  * ``--adapter-checkpoint DIR``: a BF16-LoRA training checkpoint, loaded via
    lora_policy.load_policy (adapters unmerged, FP32 head/projector, BF16 autocast).

With ``--record-dir`` every agent-view frame is saved as a JPEG; the batch
evaluator (01-openvla-oft-lora/scripts/evaluate_goal_trained_batch.py) turns
them into MP4s.  ``gpu_preflight`` here is also reused by other evaluators.
Status/frames are streamed to live_server.py (must be running).
"""
import argparse
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/openvla-oft"))
from live_client import LiveClient


def gpu_preflight(minimum_gib=18):
    """Require one GPU with at least ``minimum_gib`` free; never preempt other users."""
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"], text=True)
    devices = [[int(field.strip()) for field in line.split(",")] for line in raw.strip().splitlines()]
    if len(devices) != 1:
        raise RuntimeError("This pilot is configured for the verified single-GPU host only.")
    _, free_mib, total_mib = devices[0]
    if free_mib < minimum_gib * 1024:
        raise RuntimeError(f"GPU busy: {free_mib / 1024:.2f} GiB free; this BF16 pilot requires at least {minimum_gib} GiB free. Arrange GPU access; do not stop another user's job.")
    return {"free_mib_before": free_mib, "total_mib": total_mib, "required_free_gib": minimum_gib}


def inspect_adapter_checkpoint(checkpoint):
    """Verify a complete training export before allocating GPU memory."""
    from drawer_data import SOURCE_KEY, sha256_file
    from training_checkpoints import verify_checkpoint

    checkpoint = Path(checkpoint).resolve()
    state = verify_checkpoint(checkpoint)
    metadata = json.loads((checkpoint / "policy.json").read_text())
    if metadata["source_normalization_key"] != SOURCE_KEY:
        raise RuntimeError("Adapter must retain the source Spatial normalization")
    # Quantized checkpoints (QLoRA/QPiSSA/AutoQRA) need their own evaluators.
    if metadata["config"]["quantization"] is not None:
        raise RuntimeError("This live adapter path is BF16 LoRA, not a quantized policy")
    if metadata["optimizer_step"] != state["optimizer_step"]:
        raise RuntimeError("Adapter step metadata disagrees with its training state")
    if sha256_file(checkpoint / "dataset_statistics.json") != metadata["source_normalization_sha256"]:
        raise RuntimeError("Exported normalization checksum mismatch")
    return metadata


def load_spatial_policy(checkpoint, adapter_dir=None):
    """Return (cfg, model, action_head, proprio_projector, processor) for upstream get_action."""
    from experiments.robot.libero.run_libero_eval import GenerateConfig
    from experiments.robot.openvla_utils import get_vla, get_processor, get_action_head, get_proprio_projector
    # Same OFT inference settings as the published LIBERO evaluation: L1 head, 2 images,
    # proprio, center crop, 8-step open-loop chunks, Spatial un-normalization.
    cfg = GenerateConfig(pretrained_checkpoint=str(checkpoint), task_suite_name="libero_spatial",
                         unnorm_key="libero_spatial_no_noops", use_l1_regression=True, use_diffusion=False,
                         use_film=False, num_images_in_input=2, use_proprio=True, center_crop=True,
                         load_in_4bit=False, load_in_8bit=False, num_open_loop_steps=8)
    # Do not call initialize_model(): it overwrites the normalization key based on
    # the evaluation suite. This is a complete source-policy transfer baseline.
    if adapter_dir is not None:
        from lora_policy import load_policy, set_training
        policy = load_policy(ROOT, adapter_dir=adapter_dir)
        set_training(policy, False)
        for module in (policy.model, policy.head, policy.proprio):
            module.requires_grad_(False)
        # No merge, quantization or casting the saved FP32 adapters/head/projector
        # to BF16. Prediction uses the same BF16 autocast as training.
        return cfg, policy.model, policy.head, policy.proprio, policy.processor
    model = get_vla(cfg)
    if cfg.unnorm_key not in model.norm_stats:
        raise RuntimeError("Source normalization statistics missing")
    head = get_action_head(cfg, model.llm_dim)
    proprio = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8)
    processor = get_processor(cfg)
    return cfg, model, head, proprio, processor


def query_policy(model_parts, observation, instruction, adapted=False):
    """One policy call -> (8, 7) un-normalized action chunk."""
    from experiments.robot.robot_utils import get_action
    cfg, model, head, proprio, processor = model_parts
    context = nullcontext()
    if adapted:
        # FP32 adapters/head need BF16 autocast, matching training.
        import torch
        context = torch.autocast("cuda", dtype=torch.bfloat16)
    with context:
        return get_action(cfg, model, observation, instruction, processor=processor,
                          action_head=head, proprio_projector=proprio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["libero_spatial", "libero_goal"], default="libero_goal")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--state-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--adapter-checkpoint", type=Path,
                        help="Complete LoRA checkpoint directory; omitted means the original Spatial baseline")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Check memory and exit without loading the model")
    parser.add_argument("--simulator-preview", action="store_true", help="40 zero-action steps; explicitly NOT model inference")
    parser.add_argument("--record-dir", type=Path, help="Save agent-view rollout videos under this directory")
    args = parser.parse_args()
    if args.adapter_checkpoint and args.simulator_preview:
        parser.error("An adapter checkpoint is for model inference, not simulator-only preview")
    adapter_metadata = None
    if args.adapter_checkpoint:
        args.adapter_checkpoint = args.adapter_checkpoint.resolve()
        print("Verifying LoRA checkpoint files before model loading...", flush=True)
        adapter_metadata = inspect_adapter_checkpoint(args.adapter_checkpoint)
    if args.preflight:
        print(json.dumps({**gpu_preflight(), "adapter_checkpoint": str(args.adapter_checkpoint) if args.adapter_checkpoint else None,
                          "adapter_optimizer_step": adapter_metadata["optimizer_step"] if adapter_metadata else None}, indent=2))
        return
    if not 1 <= args.trials <= 50 or args.state_start < 0:
        parser.error("Choose 1..50 trials and a nonnegative state-start")

    # Headless MuJoCo rendering (EGL) and small CPU thread pools on the shared host.
    os.environ.update({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "LIBERO_CONFIG_PATH": str(ROOT / "config/libero"),
                       "TF_CPP_MIN_LOG_LEVEL": "2", "TF_NUM_INTRAOP_THREADS": "2", "TF_NUM_INTEROP_THREADS": "2", "OMP_NUM_THREADS": "2"})
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[args.suite]()
    if args.list_tasks:
        for task_id in range(suite.n_tasks):
            print(f"{task_id}: {suite.get_task(task_id).language}")
        return
    if not 0 <= args.task_id < suite.n_tasks:
        parser.error("Invalid task-id; use --list-tasks")
    task = suite.get_task(args.task_id)
    # LIBERO ships fixed initial simulator states per task; trials use states state_start..+trials-1.
    initial_states = suite.get_task_init_states(args.task_id)
    if args.state_start + args.trials > len(initial_states):
        parser.error("Requested trials exceed available initial states")

    # Prevent concurrent writers and overlapping model jobs from this project.
    lock = (ROOT / ".runtime/inference.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another project inference/preview process is already running")
    live = LiveClient(ROOT)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
    mode = "simulator" if args.simulator_preview else "model"
    status = {"run_id": run_id, "mode": mode, "phase": "preflight", "task": task.language,
              "suite": args.suite, "task_id": args.task_id, "episode": "—", "step": 0, "outcome": "not measured",
              "message": "Simulator-only preview" if args.simulator_preview else "Checking resources before model loading",
              "clear_frame": True}
    report = {"run_id": run_id, "mode": mode, "suite": args.suite, "task_id": args.task_id,
              "instruction": task.language, "seed": args.seed, "environment_seed": 0,
              "source_normalization_key": "libero_spatial_no_noops", "precision": "BF16" if mode == "model" else None,
              "recording": bool(args.record_dir), "episodes": [], "note": "Live visualization pilot; videos are recorded only when --record-dir is supplied."}
    policy_label = f"LoRA step {adapter_metadata['optimizer_step']}" if adapter_metadata else "Spatial baseline"
    report.update(policy_kind="lora" if adapter_metadata else "baseline",
                  adapter_checkpoint=str(args.adapter_checkpoint) if args.adapter_checkpoint else None,
                  adapter_metadata=adapter_metadata)
    if adapter_metadata:
        report["precision"] = "BF16 backbone/autocast; FP32 unmerged adapters and auxiliary weights"
    result_dir = ROOT / "outputs/inference" / run_id
    result_dir.mkdir(parents=True)
    env = None
    try:
        live.send(status)
        if mode == "model":
            report["gpu_preflight"] = gpu_preflight()
        # Keep TensorFlow's image transforms on CPU, leaving VRAM for PyTorch.
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        import numpy as np
        from PIL import Image
        from experiments.robot.libero.run_libero_eval import prepare_observation, process_action, TASK_MAX_STEPS
        from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action
        from experiments.robot.robot_utils import set_seed_everywhere
        set_seed_everywhere(args.seed)
        model_parts = None
        if mode == "model":
            checkpoint = ROOT / "checkpoints/spatial-baseline"
            provenance = checkpoint / "baseline_manifest.json"
            if not provenance.is_file():
                raise RuntimeError("Verified checkpoint not ready. Run bash scripts/prepare_baseline.sh first.")
            report["checkpoint"] = json.loads(provenance.read_text())
            status.update(phase="loading", message=f"{policy_label}: loading backbone, trained action head and proprio projector")
            live.send(status)
            # Upstream model-code synchronization searches ./prismatic relative to cwd.
            if not args.adapter_checkpoint:
                os.chdir(ROOT / "src/openvla-oft")
            model_parts = load_spatial_policy(checkpoint, adapter_dir=args.adapter_checkpoint)
        env, _ = get_libero_env(task, "openvla", resolution=256)
        for trial in range(args.trials):
            env.reset()
            state_index = args.state_start + trial
            obs = env.set_init_state(initial_states[state_index])
            status.update(phase="settling", episode=f"{trial + 1}/{args.trials}", step=0,
                          outcome="not measured", clear_frame=False, message="10 settling steps")
            live.send(status, obs, force=True)
            # Let objects settle after the state reset (standard LIBERO evaluation practice).
            for _ in range(10):
                obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
            queue = deque()
            max_steps = 40 if mode == "simulator" else TASK_MAX_STEPS[args.suite]
            success = False
            queries = 0
            began = time.monotonic()
            frame_dir = None
            if args.record_dir:
                frame_dir = args.record_dir.resolve() / f"trial-{trial + 1:02d}"
                frame_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(obs["agentview_image"][::-1, ::-1]).save(frame_dir / "frame-00000.jpg", quality=90)
            for step in range(max_steps):
                status.update(step=step, phase="preview" if mode == "simulator" else "acting")
                if mode == "simulator":
                    action = np.asarray(get_libero_dummy_action("openvla"))
                    status["message"] = "Zero-action simulator preview — NOT model predictions"
                else:
                    # Open-loop chunking: one policy query per 8 executed actions.
                    if not queue:
                        status.update(phase="inferring", message=f"{policy_label}: computing the next 8-action chunk")
                        live.send(status, obs)
                        observation, _ = prepare_observation(obs, 224)
                        actions = query_policy(model_parts, observation, task.language, adapted=bool(args.adapter_checkpoint))
                        actions = np.asarray(actions)
                        if actions.shape != (8, 7) or not np.isfinite(actions).all():
                            raise RuntimeError(f"Invalid action chunk: shape={actions.shape}")
                        queue.extend(actions)
                        queries += 1
                    # Converts the gripper command back to LIBERO's [-1, +1] convention.
                    action = process_action(queue.popleft(), "openvla")
                obs, _, done, _ = env.step(action.tolist())
                if frame_dir is not None:
                    Image.fromarray(obs["agentview_image"][::-1, ::-1]).save(frame_dir / f"frame-{step + 1:05d}.jpg", quality=90)
                status.update(step=step + 1, phase="preview" if mode == "simulator" else "acting")
                live.send(status, obs)
                if mode == "simulator":
                    time.sleep(0.15)
                elif done:
                    # `done` is LIBERO's task-completion signal = success.
                    success = True
                    break
            outcome = "preview only" if mode == "simulator" else "success" if success else "failure (horizon reached)"
            report["episodes"].append({"state_index": state_index, "outcome": outcome, "success": success if mode == "model" else None,
                                       "steps": step + 1, "action_queries": queries, "wall_seconds_with_live_ui": time.monotonic() - began})
            status.update(outcome=outcome, phase="episode finished", message="Episode ended; the displayed frame is the last frame")
            live.send(status, obs, force=True)
            print(json.dumps(report["episodes"][-1]), flush=True)
        status.update(phase="finished", message="Run complete." if args.record_dir else "Run complete. No video or image recording was made.")
        live.send(status)
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "error", error=traceback.format_exc())
        status.update(phase=report["status"], outcome="not a task-failure result", message=str(error))
        try:
            live.send(status)
        except Exception:
            pass
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            (result_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"Result metadata (no video): {result_dir / 'result.json'}", flush=True)
            lock.close()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        print(f"Cannot complete this run: {error}", file=sys.stderr)
        raise SystemExit(2)
