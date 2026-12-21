"""Complete pinned OFT policy loading and fresh BF16-backbone LoRA adaptation.

Uses the clean source classes directly; does not run checkpoint-mutating
get_vla/update_auto_map helpers or alter the downloaded reference repositories.

An OpenVLA-OFT "policy" is four parts, returned together as a SimpleNamespace:
  * ``model``     - the 7B Prismatic VLM (SigLIP+DINOv2 vision -> Llama-2 7B).
                    Frozen BF16 here; PEFT LoRA adapters are injected on top.
  * ``head``      - L1-regression action head (MLP) that turns the LLM hidden
                    states of the 56 action-token positions into 8x7 actions.
  * ``proprio``   - projector mapping the 8-D robot state into one LLM token.
  * ``processor`` - image processor + tokenizer.

The QLoRA / QPiSSA / AutoQRA arms replace only the *backbone loading* step
(quantized weights); ``action_forward`` and ``named_trainables`` are shared.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from drawer_data import SOURCE_KEY, sha256_file


def load_policy(root, adapter_dir=None):
    """Load the pretrained Spatial OFT policy; optionally attach saved LoRA adapters.

    Without ``adapter_dir`` this is the unadapted source policy (no LoRA yet).
    With ``adapter_dir`` it reloads a checkpoint written by ``train_lora.save_policy``:
    adapters + the fine-tuned action head and proprio projector.
    """
    from transformers import AutoTokenizer
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector

    checkpoint = Path(root) / "checkpoints/spatial-baseline"
    config = OpenVLAConfig.from_pretrained(checkpoint, local_files_only=True)
    model, info = OpenVLAForActionPrediction.from_pretrained(
        checkpoint, config=config, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="flash_attention_2", local_files_only=True, output_loading_info=True)
    # A silently partial load would still run, so treat any key mismatch as fatal.
    if info["missing_keys"] or info["unexpected_keys"] or info.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete backbone load: {info}")
    # OFT LIBERO setup: third-person + wrist camera -> 2 images per input.
    model.vision_backbone.set_num_images_in_input(2)
    model.config.use_cache = False
    model.language_model.config.use_cache = False
    model.norm_stats = json.loads((checkpoint / "dataset_statistics.json").read_text())
    assert SOURCE_KEY in model.norm_stats
    model.requires_grad_(False)
    model.to("cuda")
    processor = PrismaticProcessor(
        PrismaticImageProcessor.from_pretrained(checkpoint, local_files_only=True),
        AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False))
    hidden = model.config.text_config.hidden_size
    head = L1RegressionActionHead(input_dim=hidden, hidden_dim=hidden, action_dim=7)
    proprio = ProprioProjector(llm_dim=hidden, proprio_dim=8)
    # Original OFT-trained auxiliary modules (150k-step Spatial checkpoint).
    files = {"action_head": "action_head--150000_checkpoint.pt",
             "proprio_projector": "proprio_projector--150000_checkpoint.pt"}
    for name, module in [("action_head", head), ("proprio_projector", proprio)]:
        path = Path(adapter_dir) / f"{name}.pt" if adapter_dir else checkpoint / files[name]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        # Upstream checkpoints were saved from DDP and carry a "module." prefix.
        saved = {key.removeprefix("module."): value for key, value in saved.items()}
        module.load_state_dict(saved, strict=True)
        assert all(torch.equal(module.state_dict()[key], value.float()) for key, value in saved.items())
        # FP32 trainable weights/AdamW states with BF16 autocast, explicitly logged.
        module.to(device="cuda", dtype=torch.float32)
    if adapter_dir:
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        metadata = json.loads((Path(adapter_dir) / "policy.json").read_text())
        # Refuse adapters trained against different normalization or base weights.
        if metadata["source_normalization_sha256"] != sha256_file(checkpoint / "dataset_statistics.json"):
            raise RuntimeError("Adapter normalization does not match the source checkpoint")
        source_manifest = json.loads((checkpoint / "baseline_manifest.json").read_text())
        if metadata["source_revision"] != source_manifest["revision"]:
            raise RuntimeError("Adapter references a different source checkpoint revision")
        model = get_peft_model(model, LoraConfig.from_pretrained(adapter_dir))
        # PEFT 0.11 initializes adapters in the base dtype. Promote BEFORE loading
        # saved FP32 tensors, otherwise reload silently rounds the trained weights.
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.data = parameter.data.float()
        saved_adapter = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
        loading = set_peft_model_state_dict(model, saved_adapter)
        if loading.unexpected_keys:
            raise RuntimeError(f"Unexpected adapter keys: {loading.unexpected_keys}")
        # Bit-exact check that every saved adapter tensor actually landed in the model.
        actual_adapter = get_peft_model_state_dict(model, save_embedding_layers=False)
        assert set(actual_adapter) == set(saved_adapter)
        assert all(torch.equal(actual_adapter[key].cpu(), value) for key, value in saved_adapter.items())
        model.requires_grad_(False)
    return SimpleNamespace(model=model, head=head, proprio=proprio, processor=processor, checkpoint=checkpoint,
                           load_report={"backbone_missing_keys": [], "backbone_unexpected_keys": [],
                                        "auxiliary_strict_load": True, "auxiliary_values_match_checkpoint": True})


def add_fresh_lora(policy, rank=16, gradient_checkpointing=True):
    """Inject new rank-``rank`` LoRA adapters into every linear layer of the backbone.

    W' = W + (alpha / r) * B A, with A Gaussian-initialized and B = 0, so the
    adapted model starts *exactly* equal to the source policy.
    """
    from peft import LoraConfig, get_peft_model
    policy.model = get_peft_model(policy.model, LoraConfig(
        r=rank, lora_alpha=min(rank, 16), lora_dropout=0.0, target_modules="all-linear",
        init_lora_weights="gaussian", bias="none"))
    for name, parameter in policy.model.named_parameters():
        if parameter.requires_grad:
            # Only adapter tensors may be trainable inside the backbone; keep them FP32.
            if "lora_" not in name:
                raise RuntimeError(f"Unexpected trainable backbone parameter: {name}")
            parameter.data = parameter.data.float()
        elif parameter.is_floating_point() and parameter.dtype != torch.bfloat16:
            raise RuntimeError(f"Frozen backbone is not BF16: {name}: {parameter.dtype}")
    if gradient_checkpointing:
        # The outer Prismatic class does not implement this HF capability.
        # Enable it on the Llama language model, using non-reentrant recomputation.
        policy.model.get_base_model().language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    return policy


def set_training(policy, training):
    """Switch backbone, action head and proprio projector between train/eval mode together."""
    for module in (policy.model, policy.head, policy.proprio):
        module.train(training)


def action_forward(policy, batch):
    """Pinned OFT L1 forward path, including official shifted action-token mask.

    Returns ``(loss, prediction)`` where ``prediction`` is the normalized 8x7
    action chunk and ``loss`` the mean absolute error against the demonstration.
    """
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    labels = batch["labels"].to("cuda")
    # Mixed precision: BF16 compute, while trainable weights stay FP32.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = policy.model(
            input_ids=batch["input_ids"].to("cuda"), attention_mask=batch["attention_mask"].to("cuda"),
            pixel_values=batch["pixel_values"].to("cuda", dtype=torch.bfloat16), labels=labels,
            proprio=batch["proprio"].to("cuda", dtype=torch.bfloat16), proprio_projector=policy.proprio,
            output_hidden_states=True, use_cache=False, use_film=False)
        base = policy.model.get_base_model() if hasattr(policy.model, "get_base_model") else policy.model
        # Sequence layout: [vision patches of both images + 1 proprio token][text + action tokens].
        patches = base.vision_backbone.get_num_patches() * base.vision_backbone.get_num_images_in_input() + 1
        # Select the hidden states at the 8 x 7 = 56 action-token positions (OFT parallel decoding).
        mask = get_current_action_mask(labels[:, 1:]) | get_next_actions_mask(labels[:, 1:])
        if not torch.all(mask.sum(dim=1) == 56):
            raise RuntimeError("Expected exactly 8x7 action tokens per example; refusing malformed prompt")
        hidden = output.hidden_states[-1][:, patches:-1]
        action_hidden = hidden[mask].reshape(labels.shape[0], 56, -1).to(torch.bfloat16)
        prediction = policy.head.predict_action(action_hidden)
    # L1 regression on continuous actions, computed in FP32.
    target = batch["actions"].to("cuda", dtype=torch.float32)
    loss = torch.nn.functional.l1_loss(prediction.float(), target)
    return loss, prediction


def named_trainables(policy):
    """All trainable tensors, prefixed by group: adapters / action_head / proprio."""
    return [(f"{prefix}.{name}", parameter)
            for prefix, module in [("adapters", policy.model), ("action_head", policy.head), ("proprio", policy.proprio)]
            for name, parameter in module.named_parameters() if parameter.requires_grad]
