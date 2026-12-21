"""Step 1 of the QPiSSA arm: decompose the original OFT weights into adapter + residual.

PiSSA (Meng et al., NeurIPS 2024) splits every adapted weight matrix with a
truncated SVD, W = U S V^T:

    principal part  ->  trainable adapter   A = S_r^1/2 V_r^T,  B = U_r S_r^1/2
    residual        ->  frozen base         W_res = W - B A

QPiSSA then quantizes only W_res to NF4. Because the large singular directions
now live in the full-precision adapter, the quantized part carries less energy
and its quantization error is smaller than NF4(W) in plain QLoRA.

This script runs ONCE, on the BF16 Spatial source checkpoint (never on an
already-quantized model), and writes:

    <GOAL_QPISSA_RUNTIME>/pissa-init/       rank-16 adapter factors + OFT heads
    <GOAL_QPISSA_RUNTIME>/residual-source/  BF16 residual model (NF4-quantized at load)
    <GOAL_QPISSA_RUNTIME>/preparation.json  per-module audit + SHA256 of every file

Re-running it only re-verifies the checksums of an existing preparation.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

# Code/checkpoint runtime shared by all arms, and the QPiSSA run directory.
OPENVLA_LORA_RUNTIME = Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1])))
SOURCE = OPENVLA_LORA_RUNTIME / 'checkpoints' / 'spatial-baseline'
RUNTIME = Path(os.environ.get('GOAL_QPISSA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-qpissa')))
sys.path[:0] = [str(OPENVLA_LORA_RUNTIME / 'scripts'),
                str(OPENVLA_LORA_RUNTIME / 'src' / 'openvla-oft')]


def main():
    import fcntl
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora.layer import LoraLayer, Conv2d
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from train_lora import gpu_preflight
    from drawer_data import sha256_file
    from training_checkpoints import atomic_json

    RUNTIME.mkdir(exist_ok=True)
    # Shared GPU lock: never run concurrently with another training/inference job.
    lock = (OPENVLA_LORA_RUNTIME / '.runtime' / 'inference.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    # ---- Already prepared: verify checksums and make sure the OFT heads are in place.
    complete = RUNTIME / 'preparation.json'
    if complete.exists():
        report = json.loads(complete.read_text())
        for name, digest in report['files'].items():
            if sha256_file(RUNTIME / name) != digest:
                raise RuntimeError('Preparation checksum mismatch: ' + name)
        for source_name, target_name in [('action_head--150000_checkpoint.pt', 'action_head.pt'),
                                         ('proprio_projector--150000_checkpoint.pt', 'proprio_projector.pt')]:
            target = RUNTIME / 'pissa-init' / target_name
            if not target.exists():
                shutil.copy2(SOURCE / source_name, target)
            if sha256_file(target) != sha256_file(SOURCE / source_name):
                raise RuntimeError('Initial auxiliary head mismatch')
            report['files'][str(target.relative_to(RUNTIME))] = sha256_file(target)
        atomic_json(complete, report)
        print('Existing QPiSSA decomposition verified.', flush=True)
        return

    # ---- Fresh preparation: verify the pinned source checkpoint first.
    before = gpu_preflight()
    manifest = json.loads((SOURCE / 'baseline_manifest.json').read_text())
    for item in manifest['files']:
        if item['name'].endswith(('.pt', '.safetensors')) or item['name'] == 'dataset_statistics.json':
            if sha256_file(SOURCE / item['name']) != item['sha256']:
                raise RuntimeError('Original source checksum mismatch')
    residual, adapter = RUNTIME / 'residual-source', RUNTIME / 'pissa-init'
    # A half-written preparation is kept for inspection rather than silently overwritten.
    if residual.exists() or adapter.exists():
        raise RuntimeError('Preserving incomplete preparation; inspect before retry')

    began = time.monotonic()
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    model, info = OpenVLAForActionPrediction.from_pretrained(
        SOURCE, torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True,
        attn_implementation='flash_attention_2', output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info.get('mismatched_keys'):
        raise RuntimeError('Incomplete original source load')
    model.to('cuda')

    # PEFT's own PiSSA init is wrapped so that every module is audited: after the
    # split, W_res + scale * B A must reproduce the original W (relative error < 1%).
    rows = []
    original_init = LoraLayer.pissa_init
    original_conv_reset = Conv2d.reset_lora_parameters

    def audited_init(layer, adapter_name, init_lora_weights):
        start = time.monotonic()
        original_weight = layer.get_base_layer().weight.detach().float().clone()
        if original_weight.ndim == 2:
            # Linear layer: PEFT's implementation (fast randomized SVD, niter=4).
            original_init(layer, adapter_name, init_lora_weights)
        elif original_weight.ndim == 4:
            # PEFT's PiSSA init expects 2-D Linear weights; for Conv2d adapters
            # (vision patch embeddings) the same decomposition is done by hand.
            # Conv adapter B(A(x)) is the same low-rank product on flattened kernels.
            matrix = original_weight.flatten(1)
            u, singular, v = torch.svd_lowrank(matrix, q=layer.r[adapter_name], niter=4)
            scale = layer.scaling[adapter_name]
            # Split sqrt(S) between A and B; divide by the LoRA scale so scale*B@A = U_r S_r V_r^T.
            root = (singular / scale).sqrt()
            a = root[:, None] * v.T
            b = u * root[None, :]
            layer.lora_A[adapter_name].weight.data = a.reshape_as(layer.lora_A[adapter_name].weight)
            layer.lora_B[adapter_name].weight.data = b.reshape_as(layer.lora_B[adapter_name].weight)
            # Residual = W - principal part; this is what stays frozen.
            layer.get_base_layer().weight.data = (
                original_weight - scale * (b @ a).reshape_as(original_weight)
            ).to(layer.get_base_layer().weight.dtype)
        else:
            raise RuntimeError('Unsupported PiSSA weight dimensions')
        with torch.no_grad():
            reconstructed = layer.get_base_layer().weight.float() + layer.scaling[adapter_name] * (
                layer.lora_B[adapter_name].weight.float().flatten(1)
                @ layer.lora_A[adapter_name].weight.float().flatten(1)
            ).reshape_as(original_weight)
            relative = float(torch.linalg.vector_norm(reconstructed - original_weight)
                             / torch.linalg.vector_norm(original_weight))
        if not relative < 0.01:
            raise RuntimeError('PiSSA recomposition relative error exceeds 1%')
        rows.append(dict(shape=list(original_weight.shape), relative_recomposition_error=relative,
                         seconds=time.monotonic() - start))
        del original_weight, reconstructed
        if len(rows) % 10 == 0:
            print(f'PiSSA decomposed {len(rows)} linear modules', flush=True)

    LoraLayer.pissa_init = audited_init

    def conv_reset(layer, adapter_name, init_lora_weights):
        if init_lora_weights == 'pissa_niter_4':
            return audited_init(layer, adapter_name, init_lora_weights)
        return original_conv_reset(layer, adapter_name, init_lora_weights)

    Conv2d.reset_lora_parameters = conv_reset
    try:
        # Same adapter shape as the LoRA/QLoRA arms: rank 16, alpha 16, all linear layers.
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0,
                                                 target_modules='all-linear',
                                                 init_lora_weights='pissa_niter_4', bias='none'))
    finally:
        LoraLayer.pissa_init = original_init
        Conv2d.reset_lora_parameters = original_conv_reset

    # Coverage and capacity must match the other arms exactly (55,414,144 adapter params).
    names = [name for name, module in model.named_modules()
             if hasattr(module, 'lora_A') and 'default' in module.lora_A]
    if len(names) != len(rows):
        raise RuntimeError(f'Unexpected PiSSA coverage: {len(names)}')
    count = sum(p.numel() for name, p in model.named_parameters() if 'lora_' in name)
    if count != 55414144:
        raise RuntimeError(f'Adapter capacity differs from matched baseline: {count}')
    # Trainable adapters are stored in FP32, like the other arms.
    for name, parameter in model.named_parameters():
        if 'lora_' in name:
            parameter.data = parameter.data.float().contiguous()

    # Future loads attach saved factors without re-running SVD on a quantized residual.
    model.peft_config['default'].init_lora_weights = True
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    shutil.copy2(SOURCE / 'action_head--150000_checkpoint.pt', adapter / 'action_head.pt')
    shutil.copy2(SOURCE / 'proprio_projector--150000_checkpoint.pt', adapter / 'proprio_projector.pt')

    # unload() drops the adapters and leaves the base layers holding W_res.
    model = model.unload()
    model.save_pretrained(residual, safe_serialization=True, max_shard_size='4GB')
    for name in ['action_head--150000_checkpoint.pt', 'proprio_projector--150000_checkpoint.pt',
                 'dataset_statistics.json', 'preprocessor_config.json', 'tokenizer_config.json',
                 'tokenizer.json', 'tokenizer.model', 'special_tokens_map.json', 'added_tokens.json']:
        if (SOURCE / name).is_file():
            shutil.copy2(SOURCE / name, residual / name)

    report = dict(
        method='QPiSSA', original_source=str(SOURCE),
        original_manifest_sha256=sha256_file(SOURCE / 'baseline_manifest.json'),
        original_revision=manifest['revision'], rank=16, alpha=16, dropout=0.0, seed=7,
        initialization='pissa_niter_4', residual_storage='bfloat16 before NF4 load',
        adapter_storage='float32', modules=names, module_audits=rows,
        max_relative_recomposition_error=max(row['relative_recomposition_error'] for row in rows),
        preparation_seconds=time.monotonic() - began, gpu_preflight=before,
        # Training and evaluation refuse to start unless every one of these hashes matches.
        files={str(p.relative_to(RUNTIME)): sha256_file(p)
               for folder in [residual, adapter] for p in sorted(folder.iterdir()) if p.is_file()})
    atomic_json(complete, report)
    print('Preparation complete: ' + str(complete), flush=True)
    print('Maximum recomposition error: ' + str(report['max_relative_recomposition_error']), flush=True)


if __name__ == '__main__':
    main()
