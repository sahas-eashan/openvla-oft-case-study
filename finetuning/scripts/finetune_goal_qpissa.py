"""Step 3 of the QPiSSA arm: matched ten-task Goal training on NF4(W_res).

No new training loop here. This wrapper reuses the shared BF16 trainer
(common/finetune_lora.py via finetune_goal_lora.py) and the QLoRA loader
(02-qlora/scripts/verify_qlora.py), and patches three things:

  1. the frozen base is the PiSSA residual (residual-source), loaded as
     nested NF4 with BF16 compute, NOT the original Spatial weights;
  2. the adapters start from the saved PiSSA factors (pissa-init), so the
     trainer's "inject fresh Gaussian LoRA" step is turned off;
  3. AdamW is swapped for bitsandbytes PagedAdamW32bit, as in QLoRA.

Everything else (data, loss, schedule, validation and checkpoint selection) is
the matched protocol shared with the LoRA and QLoRA arms.

Usage: python finetune_goal_qpissa.py --config <goal-qpissa-config.json> [--dry-run | --train ...]
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get('GOAL_QPISSA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-qpissa')))
# Run outputs, data links and checkpoints of the shared trainer resolve under the QPiSSA runtime.
os.environ['GOAL_RUN_ROOT'] = str(RUNTIME)
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / '02-qlora' / 'scripts'),
                str(Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1]))) / 'scripts'),
                str(Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1]))) / 'src' / 'openvla-oft')]


def main():
    import json
    import bitsandbytes as bnb
    import torch
    import lora_policy
    import verify_qlora
    import finetune_goal_lora as goal
    from finetune_qlora import qlora_tensor_digest
    from drawer_data import sha256_file

    # Refuse to train on a residual/adapter pair that differs from the audited preparation.
    preparation = RUNTIME / 'preparation.json'
    audit = json.loads(preparation.read_text())
    for name, digest in audit['files'].items():
        if sha256_file(RUNTIME / name) != digest:
            raise RuntimeError('PiSSA preparation checksum mismatch: ' + name)

    trainer = goal.trainer
    # NF4-aware integrity hash (same as QLoRA) for the "frozen weights unchanged" check.
    trainer.tensor_digest = qlora_tensor_digest
    original_plan = goal.plan

    def plan(root, cfg):
        if (cfg['frozen_weights'], cfg['quantization'], cfg['optimizer'], cfg['rank']) != (
                'nf4', 'nf4-double-quant', 'paged_adamw_32bit', 16):
            raise ValueError('Unsupported QPiSSA configuration')
        if cfg['preparation_sha256'] != sha256_file(preparation):
            raise ValueError('PiSSA initialization changed')
        # The base planner validates the BF16 LoRA schema, so present the config in that form.
        value = original_plan(root, dict(cfg, frozen_weights='bfloat16', quantization=None))
        value.update(backbone_storage='NF4 double-quantized PiSSA residual',
                     optimizer='PagedAdamW32bit', gpu_execution=True)
        return value

    trainer.training_plan = plan

    # The QLoRA loader quantizes whatever SOURCE points to: point it at W_res.
    verify_qlora.SOURCE = RUNTIME / 'residual-source'

    def load(root, adapter_dir=None):
        # New run -> PiSSA initial factors; resume -> the saved checkpoint's adapters.
        adapter = Path(adapter_dir) if adapter_dir else RUNTIME / 'pissa-init'
        policy = verify_qlora.load_policy(adapter=adapter, gradient_checkpointing=True)
        # Normalization statistics and provenance still refer to the original source.
        policy.checkpoint = Path(audit['original_source'])
        linear = [m for m in policy.model.modules() if isinstance(m, bnb.nn.Linear4bit)]
        if not linear or any(m.weight.quant_type != 'nf4' or not m.weight.quant_state.nested
                             or m.compute_dtype != torch.bfloat16 for m in linear):
            raise RuntimeError('NF4 residual verification failed')
        policy.load_report = dict(
            method='QPiSSA', source=audit['original_source'], residual_source=str(verify_qlora.SOURCE),
            adapter=str(adapter), preparation_sha256=sha256_file(preparation),
            verified_linear4bit_modules=len(linear), initialization='pissa_niter_4',
            double_quantization=True, compute_dtype='bfloat16')
        return policy

    lora_policy.load_policy = load
    # Adapters already hold the PiSSA principal components; never overwrite them with fresh LoRA.
    lora_policy.add_fresh_lora = lambda policy, rank, gradient_checkpointing: None

    # bitsandbytes stores the optimizer step as a plain int; the shared resume check
    # calls state['step'].item(), so wrap it in an int subclass that has .item().
    class StepCounter(int):
        def item(self):
            return int(self)

    class ResumablePagedAdamW32bit(bnb.optim.PagedAdamW32bit):
        def load_state_dict(self, state_dict):
            result = super().load_state_dict(state_dict)
            for state in self.state.values():
                if isinstance(state.get('step'), int):
                    state['step'] = StepCounter(state['step'])
            return result

    # The shared trainer constructs torch.optim.AdamW; substitute the paged 32-bit optimizer.
    original = torch.optim.AdamW

    def optimizer(params, **kwargs):
        kwargs.pop('foreach', None)
        return ResumablePagedAdamW32bit(params, **kwargs)

    torch.optim.AdamW = optimizer
    try:
        trainer.main()
    finally:
        torch.optim.AdamW = original


if __name__ == '__main__':
    main()
