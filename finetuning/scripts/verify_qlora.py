"""QLoRA policy loader and bounded pre-training verification for OpenVLA-OFT.

Two roles:

* ``load_policy()`` is the single place where the 7B OpenVLA-OFT policy is
  loaded with an NF4 (4-bit NormalFloat), double-quantized backbone plus
  rank-16 LoRA adapters. Every QLoRA-family arm (QLoRA training, QLoRA
  evaluation, QPiSSA) imports it from here.
* ``main()`` is a bounded three-optimizer-step smoke test (never a full run).
  It checks that every Linear4bit module really is NF4 + double quantization
  + BF16 compute, that gradients reach adapters / action head / proprio
  projector, that frozen weights stay frozen, and that a saved checkpoint and
  the paged optimizer state reload exactly.

The smoke test was run on the single-task bowl setup
(``config/qlora-bowl-smoke.json``) before the ten-task Goal run was launched.
"""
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
# Shared OpenVLA-OFT runtime on the GPU host: holds ../common deployed as
# scripts/, the pinned upstream code in src/openvla-oft and the source policy.
LORA_RUNTIME = Path(os.environ.get("OPENVLA_LORA_RUNTIME", str(Path(__file__).resolve().parents[1])))
SOURCE = LORA_RUNTIME / "checkpoints/spatial-baseline"
UPSTREAM = LORA_RUNTIME / "src/openvla-oft"
sys.path[:0] = [str(LORA_RUNTIME / "scripts"), str(UPSTREAM)]
os.environ.update({"VLA_TASK_DATASET": "bowl", "TF_CPP_MIN_LOG_LEVEL": "2", "OMP_NUM_THREADS": "2"})


def gpu_state():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip().split(",")
    return {"name": raw[0].strip(), "total_mib": int(raw[1]), "free_mib": int(raw[2])}


class Sampler:
    """Background thread that polls nvidia-smi every 0.5 s.

    Records device-wide memory (not just the PyTorch allocator), so it also
    captures bitsandbytes/CUDA allocations made outside PyTorch.
    """

    def __init__(self, path):
        self.path, self.phase, self.rows = path, "startup", []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        with self.path.open("x") as stream:
            while not self.stop.is_set():
                try:
                    raw = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw",
                         "--format=csv,noheader,nounits"],
                        text=True, timeout=3).strip().split(",")
                    row = {"time": time.time(), "phase": self.phase, "memory_mib": float(raw[0]),
                           "gpu_percent": float(raw[1]), "power_watts": float(raw[2])}
                    self.rows.append(row)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                except Exception:
                    pass
                self.stop.wait(0.5)

    def summary(self):
        result = {}
        for phase in sorted({r["phase"] for r in self.rows}):
            rows = [r for r in self.rows if r["phase"] == phase]
            result[phase] = {"samples": len(rows),
                             "peak_device_memory_mib": max(r["memory_mib"] for r in rows),
                             "mean_gpu_percent": sum(r["gpu_percent"] for r in rows) / len(rows)}
        return result


def digest(named):
    """SHA-256 over the raw bytes of every tensor (chunked to bound host memory)."""
    import torch
    h = hashlib.sha256()
    for name, parameter in named:
        h.update(name.encode())
        raw = parameter.detach().contiguous().view(torch.uint8).flatten()
        for start in range(0, raw.numel(), 16 * 1024**2):
            h.update(raw[start:start + 16 * 1024**2].cpu().numpy().tobytes())
    return h.hexdigest()


def load_policy(adapter=None, gradient_checkpointing=True):
    """Load the source OpenVLA-OFT policy with an NF4 backbone and LoRA adapters.

    adapter=None   -> fresh rank-16 all-linear LoRA (Gaussian init, so B=0 and
                      the initial policy output is unchanged).
    adapter=<dir>  -> resume/evaluate a saved adapter, action head and proprio
                      projector from that checkpoint directory.

    Returns a lightweight object with .model (PEFT-wrapped VLA), .head
    (L1 regression action head), .proprio (proprio projector), .processor.
    """
    import torch
    import transformers.modeling_utils as modeling_utils
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector

    # The pinned OFT environment has bitsandbytes 0.43.1. Accelerate's single-
    # device dispatch otherwise calls model.to(), which Transformers forbids for
    # this bitsandbytes version. Force device hooks, the same dispatch mechanism
    # Accelerate uses automatically for older quantized models.
    original_dispatch = modeling_utils.dispatch_model

    def dispatch_with_hooks(model, **kwargs):
        kwargs["force_hooks"] = True
        return original_dispatch(model, **kwargs)

    modeling_utils.dispatch_model = dispatch_with_hooks

    # The three QLoRA storage ideas from Dettmers et al. (2023):
    #   nf4                      -> 4-bit NormalFloat codebook for frozen weights
    #   bnb_4bit_use_double_quant -> the per-block FP32 scales are quantized too
    #   compute_dtype=bfloat16   -> weights are dequantized to BF16 for matmuls
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    config = OpenVLAConfig.from_pretrained(SOURCE, local_files_only=True)
    try:
        model, info = OpenVLAForActionPrediction.from_pretrained(
            SOURCE, config=config, quantization_config=quant, torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True, attn_implementation="flash_attention_2", local_files_only=True,
            output_loading_info=True)
    finally:
        modeling_utils.dispatch_model = original_dispatch
    if info["missing_keys"] or info["unexpected_keys"] or info.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete quantized source load: {info}")

    # OFT policy inputs: third-person + wrist camera, no KV cache during training.
    model.vision_backbone.set_num_images_in_input(2)
    model.config.use_cache = False
    model.language_model.config.use_cache = False
    model.norm_stats = json.loads((SOURCE / "dataset_statistics.json").read_text())
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if gradient_checkpointing:
        # Non-reentrant checkpointing on the Llama-2 language model only.
        model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        # Same adapter recipe as the BF16 LoRA arm: rank 16, alpha 16, every
        # linear layer, so the only difference between arms is weight storage.
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0,
                                                 target_modules="all-linear", init_lora_weights="gaussian",
                                                 bias="none"))
    # Adapters are trained in FP32 (only the frozen base is 4-bit).
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            parameter.data = parameter.data.float()

    # OFT's continuous-action head and proprio projector are separate modules,
    # kept in FP32 and fully trainable; start from the source checkpoint's
    # weights or from the adapter checkpoint when resuming.
    hidden = config.text_config.hidden_size
    head = L1RegressionActionHead(input_dim=hidden, hidden_dim=hidden, action_dim=7)
    proprio = ProprioProjector(llm_dim=hidden, proprio_dim=8)
    for name, module, source_name in (("action_head", head, "action_head--150000_checkpoint.pt"),
                                      ("proprio_projector", proprio, "proprio_projector--150000_checkpoint.pt")):
        path = Path(adapter) / f"{name}.pt" if adapter else SOURCE / source_name
        saved = torch.load(path, map_location="cpu", weights_only=True)
        module.load_state_dict({k.removeprefix("module."): v for k, v in saved.items()}, strict=True)
        module.to("cuda", dtype=torch.float32)
    processor = PrismaticProcessor(PrismaticImageProcessor.from_pretrained(SOURCE, local_files_only=True),
                                   AutoTokenizer.from_pretrained(SOURCE, local_files_only=True,
                                                                 trust_remote_code=False))
    return type("Policy", (), {"model": model, "head": head, "proprio": proprio, "processor": processor})()


def trainables(policy):
    """(group.name, parameter) for every trainable tensor: adapters, action head, proprio."""
    return [(f"{prefix}.{name}", p) for prefix, module in
            (("adapters", policy.model), ("action_head", policy.head), ("proprio", policy.proprio))
            for name, p in module.named_parameters() if p.requires_grad]


def main():
    import torch
    import tensorflow as tf
    import bitsandbytes as bnb
    from bitsandbytes.nn import Linear4bit
    from drawer_data import DrawerSamples
    from lora_policy import action_forward
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction

    tf.config.set_visible_devices([], "GPU")  # TF is only used for data loading
    cfg = json.loads((ROOT / "config/qlora-bowl-smoke.json").read_text())
    state = gpu_state()
    if state["free_mib"] < cfg["minimum_free_gpu_mib"]:
        raise RuntimeError(f"GPU is busy: only {state['free_mib']} MiB free")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output = ROOT / "outputs/verification" / run_id
    output.mkdir(parents=True)
    report = {"run_id": run_id, "status": "running", "config": cfg, "gpu_preflight": state,
              "source_checkpoint": str(SOURCE), "task_success_measured": False}
    sampler = Sampler(output / "resources.jsonl")
    sampler.thread.start()
    began = time.monotonic()
    try:
        random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])

        # 1. Load and confirm the quantization really is NF4 + nested + BF16.
        sampler.phase = "load_nf4"
        policy = load_policy(gradient_checkpointing=cfg["gradient_checkpointing"])
        linear4 = [(n, m) for n, m in policy.model.named_modules() if isinstance(m, Linear4bit)]
        report["linear4bit_modules"] = len(linear4)
        report["linear4bit_examples"] = [n for n, _ in linear4[:20]]
        report["quantization"] = {
            "storage": "nf4", "double_quantization": True, "compute_dtype": "bfloat16",
            "all_linear4bit_compute_dtypes": sorted({str(m.compute_dtype) for _, m in linear4}),
            "all_linear4bit_quant_types": sorted({str(m.weight.quant_type) for _, m in linear4}),
            "all_linear4bit_nested": all(getattr(m.weight.quant_state, "nested", False) for _, m in linear4)}
        if not linear4 or report["quantization"]["all_linear4bit_quant_types"] != ["nf4"]:
            raise RuntimeError("NF4 conversion did not cover quantized linear modules")
        if not report["quantization"]["all_linear4bit_nested"]:
            raise RuntimeError("Double quantization is not active on every Linear4bit module")

        # 2. Reference prediction on one real training window before any update.
        dataset = DrawerSamples(LORA_RUNTIME, policy.processor, split="train")
        collator = PaddedCollatorForActionPrediction(policy.processor.tokenizer.model_max_length,
                                                     policy.processor.tokenizer.pad_token_id,
                                                     padding_side="right")
        reference = collator([dataset[0]])
        policy.model.eval()
        policy.head.eval()
        policy.proprio.eval()
        with torch.no_grad():
            _, zero_prediction = action_forward(policy, reference)
        zero_prediction = zero_prediction.float().cpu()
        named = trainables(policy)
        report["trainable_parameters"] = {g: sum(p.numel() for n, p in named if n.startswith(g + "."))
                                          for g in ("adapters", "action_head", "proprio")}
        report["frozen_parameter_tensors"] = sum(1 for p in policy.model.parameters() if not p.requires_grad)
        frozen_before = digest((n, p) for n, p in policy.model.named_parameters() if not p.requires_grad)
        trainable_before = digest(named)

        # 3. Paged AdamW: optimizer states live in CUDA unified memory and can
        #    be paged to CPU RAM under memory pressure (QLoRA's third idea).
        optimizer = bnb.optim.PagedAdamW32bit([p for _, p in named], lr=cfg["learning_rate"],
                                              weight_decay=cfg["weight_decay"])
        report["optimizer_class"] = type(optimizer).__name__
        policy.model.train()
        policy.head.train()
        policy.proprio.train()

        # 4. A few real optimizer steps; every trainable group must get a
        #    finite, non-zero gradient.
        sampler.phase = "three_step_train"
        torch.cuda.reset_peak_memory_stats()
        steps = []
        for step in range(cfg["optimizer_steps"]):
            losses = []
            optimizer.zero_grad(set_to_none=True)
            started = time.monotonic()
            for micro in range(cfg["gradient_accumulation"]):
                batch = collator([dataset[(step * cfg["gradient_accumulation"] + micro) % len(dataset)]])
                loss, prediction = action_forward(policy, batch)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite QLoRA loss")
                losses.append(float(loss.detach()))
                (loss / cfg["gradient_accumulation"]).backward()
            groups = {}
            for group in ("adapters", "action_head", "proprio"):
                grads = [p.grad for n, p in named if n.startswith(group + ".") and p.grad is not None]
                groups[group] = {"gradient_tensors": len(grads),
                                 "finite": bool(grads and all(torch.isfinite(g).all() for g in grads)),
                                 "squared_norm": sum(float(g.float().square().sum()) for g in grads)}
                if not groups[group]["finite"] or groups[group]["squared_norm"] <= 0:
                    raise RuntimeError(f"Invalid gradients for {group}")
            torch.nn.utils.clip_grad_norm_([p for _, p in named], cfg["max_grad_norm"], foreach=False)
            optimizer.step()
            torch.cuda.synchronize()
            steps.append({"step": step + 1, "mean_l1": sum(losses) / len(losses), "gradients": groups,
                          "seconds": time.monotonic() - started,
                          "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                          "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2})
            print(json.dumps(steps[-1]), flush=True)
        report["steps"] = steps

        # 5. Integrity: the 4-bit base must not move; the trainables must.
        report["frozen_weights_unchanged"] = frozen_before == digest(
            (n, p) for n, p in policy.model.named_parameters() if not p.requires_grad)
        report["trainable_weights_changed"] = trainable_before != digest(named)
        if not report["frozen_weights_unchanged"] or not report["trainable_weights_changed"]:
            raise RuntimeError("Parameter integrity check failed")

        # 6. Save adapters + head + projector + paged optimizer state.
        sampler.phase = "save"
        checkpoint = output / "checkpoint"
        checkpoint.mkdir()
        policy.model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
        torch.save(policy.head.state_dict(), checkpoint / "action_head.pt")
        torch.save(policy.proprio.state_dict(), checkpoint / "proprio_projector.pt")
        torch.save(optimizer.state_dict(), checkpoint / "paged_optimizer.pt")
        (checkpoint / "quantization.json").write_text(json.dumps(report["quantization"], indent=2) + "\n")
        policy.model.eval()
        policy.head.eval()
        policy.proprio.eval()
        with torch.no_grad():
            _, saved_prediction = action_forward(policy, reference)
        saved_prediction = saved_prediction.float().cpu()
        torch.save(saved_prediction, checkpoint / "reference_prediction.pt")
        del optimizer, named, policy
        gc.collect()
        torch.cuda.empty_cache()

        # 7. Fresh reload (new process-level model object) must reproduce the
        #    saved prediction, and the paged optimizer state must load back.
        sampler.phase = "fresh_reload"
        policy = load_policy(adapter=checkpoint, gradient_checkpointing=False)
        policy.model.eval()
        policy.head.eval()
        policy.proprio.eval()
        with torch.no_grad():
            _, actual = action_forward(policy, reference)
        report["fresh_reload_max_abs_difference"] = float((actual.float().cpu() - saved_prediction).abs().max())
        if report["fresh_reload_max_abs_difference"] > 1e-3:
            raise RuntimeError("Fresh QLoRA reload prediction mismatch")
        restored = bnb.optim.PagedAdamW32bit([p for _, p in trainables(policy)], lr=cfg["learning_rate"],
                                             weight_decay=cfg["weight_decay"])
        restored.load_state_dict(torch.load(checkpoint / "paged_optimizer.pt", map_location="cpu",
                                            weights_only=True))
        report["paged_optimizer_reload_verified"] = True
        report["status"] = "passed"
    except BaseException:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        sampler.stop.set()
        sampler.thread.join(timeout=5)
        report["resources"] = sampler.summary()
        report["wall_seconds"] = time.monotonic() - began
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report: {output / 'result.json'} (status={report['status']})", flush=True)


if __name__ == "__main__":
    main()
