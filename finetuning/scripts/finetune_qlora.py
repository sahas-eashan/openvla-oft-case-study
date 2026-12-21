"""QLoRA adapter for the shared OpenVLA-OFT full-training loop.

The BF16 LoRA trainer in ../common/finetune_lora.py already implements data
loading, validation-based checkpoint selection, resumable checkpoints and
integrity audits. Rather than duplicating it, QLoRA swaps in three pieces:

* ``qlora_load_policy``   -> load the NF4 backbone via verify_qlora.load_policy
* ``qlora_tensor_digest`` -> frozen-weight hash that tolerates one known
                             bitsandbytes runtime cast (see its docstring)
* PagedAdamW32bit         -> replaces torch.optim.AdamW inside the trainer

``main()`` is the earlier single-task (LIBERO Goal "put the bowl on the
plate") run. The ten-task Goal run in finetune_goal_qlora.py reuses
``qlora_load_policy`` and ``qlora_tensor_digest`` from this file.
"""
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get("OPENVLA_LORA_RUNTIME", str(Path(__file__).resolve().parents[1])))
os.environ.update({"VLA_TASK_DATASET": "bowl", "TF_CPP_MIN_LOG_LEVEL": "2", "OMP_NUM_THREADS": "2"})
sys.path[:0] = [str(ROOT / "scripts"), str(RUNTIME / "scripts"), str(RUNTIME / "src/openvla-oft")]

from verify_qlora import load_policy as load_quantized_policy


def qlora_tensor_digest(named_parameters):
    """Hash frozen state after canonicalizing bitsandbytes' one-time bias cast.

    Linear4bit casts vision attention projection biases from FP32 to the BF16
    input dtype on first use. Canonicalizing only those known runtime-cast
    biases preserves the audit for every tensor while avoiding a false change.
    """
    import torch
    digest = hashlib.sha256()
    suffix = ".attn.proj.base_layer.bias"
    for name, parameter in named_parameters:
        digest.update(name.encode())
        value = parameter.detach()
        if name.endswith(suffix) and "vision_backbone" in name:
            value = value.to(torch.bfloat16)
        raw = value.contiguous().view(torch.uint8).flatten()
        for start in range(0, raw.numel(), 16 * 1024**2):
            digest.update(raw[start:start + 16 * 1024**2].cpu().numpy().tobytes())
    return digest.hexdigest()


def qlora_load_policy(root, adapter_dir=None):
    """Drop-in for lora_policy.load_policy(root, adapter_dir) with an NF4 backbone."""
    policy = load_quantized_policy(adapter=adapter_dir, gradient_checkpointing=True)
    # The shared trainer copies dataset_statistics.json from policy.checkpoint
    # into every saved checkpoint, so point it at the original source policy.
    policy.checkpoint = RUNTIME / "checkpoints/spatial-baseline"
    policy.load_report = {
        "source": str(RUNTIME / "checkpoints/spatial-baseline"),
        "adapter": str(adapter_dir) if adapter_dir else None,
        "backbone_storage": "nf4",
        "double_quantization": True,
        "compute_dtype": "bfloat16",
    }
    return policy


def qlora_plan(root, config):
    """Single-task training plan (bowl split); verifies the committed split checksum."""
    from full_training_utils import split_summary
    from drawer_data import sha256_file
    manifest = RUNTIME / "manifests/bowl_split.json"
    if sha256_file(manifest) != config["split_sha256"]:
        raise ValueError("Committed bowl split checksum mismatch")
    splits = split_summary(json.loads(manifest.read_text()))
    per_epoch = math.ceil(splits["train"]["samples"] / config["gradient_accumulation"])
    steps = config["epochs"] * per_epoch
    if config.get("max_steps") is not None:
        steps = min(steps, config["max_steps"])
    return {"splits": splits, "optimizer_steps_per_epoch": per_epoch,
            "planned_optimizer_steps": steps, "effective_batch_size": config["gradient_accumulation"],
            "final_partial_batch": "Use actual microbatch count; do not drop samples",
            "selection_metric": "Sample-weighted validation action L1", "test_data_used": False,
            "gpu_execution": True, "backbone_storage": "NF4 with double quantization",
            "optimizer": "PagedAdamW32bit"}


def main():
    import bitsandbytes as bnb
    import torch
    import lora_policy

    # Load a private copy of the shared trainer and patch its hooks.
    spec = importlib.util.spec_from_file_location("oft_full_trainer", RUNTIME / "scripts/finetune_lora.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.ROOT = ROOT
    trainer.training_plan = qlora_plan
    trainer.tensor_digest = qlora_tensor_digest
    lora_policy.load_policy = qlora_load_policy
    # load_policy already attached fresh adapters; the trainer must not add more.
    lora_policy.add_fresh_lora = lambda policy, rank, gradient_checkpointing: None

    class StepCounter(int):
        """Integer counter compatible with the inherited PyTorch resume audit."""
        def item(self):
            return int(self)

    class ResumablePagedAdamW32bit(bnb.optim.PagedAdamW32bit):
        """bitsandbytes stores 'step' as a Python int; the trainer's resume
        check calls .item() as for PyTorch tensors, so wrap it on load."""
        def load_state_dict(self, state_dict):
            result = super().load_state_dict(state_dict)
            for state in self.state.values():
                if "step" in state and isinstance(state["step"], int):
                    state["step"] = StepCounter(state["step"])
            return result

    # The trainer constructs torch.optim.AdamW; temporarily redirect it.
    original_adamw = torch.optim.AdamW

    def paged_adamw(params, **kwargs):
        kwargs.pop("foreach", None)  # PyTorch-only option, unsupported by bitsandbytes.
        return ResumablePagedAdamW32bit(params, **kwargs)

    torch.optim.AdamW = paged_adamw
    try:
        trainer.main()
    finally:
        torch.optim.AdamW = original_adamw


if __name__ == "__main__":
    main()
