"""Ten-task LIBERO Goal QLoRA training (the run reported in this folder).

Layering (each layer only monkey-patches the one below it):

    ../common/finetune_lora.py      generic resumable OFT trainer (BF16 LoRA)
    ../common/finetune_goal_lora.py ten-task Goal data, split plan, macro-task validation
    finetune_goal_qlora.py          NF4 backbone, QLoRA integrity hash, PagedAdamW32bit

So the data, validation metric, checkpoint selection and logging are byte-for-
byte the same code as the BF16 LoRA arm; only weight storage and optimizer differ.

Usage (normally via start_goal_qlora.py):
    python finetune_goal_qlora.py --config goal-qlora-config.json --dry-run
    python finetune_goal_qlora.py --config goal-qlora-config.json --train [--resume CKPT]
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# All outputs (runs, checkpoints) go to this arm's own runtime directory.
os.environ.setdefault('GOAL_RUN_ROOT', os.environ.get('GOAL_QLORA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-qlora')))
RUNTIME = Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1])))
sys.path[:0] = [str(ROOT / 'scripts'), str(RUNTIME / 'scripts'),
                str(RUNTIME / 'src/openvla-oft')]


def main():
    import bitsandbytes as bnb
    import torch
    import lora_policy
    import finetune_goal_lora as goal
    from finetune_qlora import qlora_load_policy, qlora_tensor_digest

    trainer = goal.trainer
    trainer.tensor_digest = qlora_tensor_digest

    original_plan = goal.plan

    def plan(root, cfg):
        if (cfg['frozen_weights'], cfg['quantization'], cfg['optimizer'], cfg['rank']) != (
                'nf4', 'nf4-double-quant', 'paged_adamw_32bit', 16):
            raise ValueError('Unsupported Goal QLoRA configuration')
        # Reuse split/budget checks after translating only BF16-specific storage fields.
        value = original_plan(root, dict(cfg, frozen_weights='bfloat16', quantization=None))
        value.update(gpu_execution=True, backbone_storage='NF4 with double quantization',
                     optimizer='PagedAdamW32bit')
        return value

    trainer.training_plan = plan

    def load(root, adapter_dir=None):
        # Fail fast unless every quantized layer is NF4 + nested quantization + BF16 compute.
        policy = qlora_load_policy(root, adapter_dir)
        linear = [m for m in policy.model.modules() if isinstance(m, bnb.nn.Linear4bit)]
        if not linear or any(m.weight.quant_type != 'nf4' or not m.weight.quant_state.nested
                             or m.compute_dtype != torch.bfloat16 for m in linear):
            raise RuntimeError('NF4/double-quantization/BF16 verification failed')
        policy.load_report['verified_linear4bit_modules'] = len(linear)
        return policy

    lora_policy.load_policy = load
    # load_policy already attached fresh adapters; the trainer must not add more.
    lora_policy.add_fresh_lora = lambda policy, rank, gradient_checkpointing: None

    class StepCounter(int):
        """bitsandbytes keeps 'step' as int; the resume audit expects .item()."""
        def item(self):
            return int(self)

    class ResumablePagedAdamW32bit(bnb.optim.PagedAdamW32bit):
        def load_state_dict(self, state_dict):
            result = super().load_state_dict(state_dict)
            for state in self.state.values():
                if isinstance(state.get('step'), int):
                    state['step'] = StepCounter(state['step'])
            return result

    # Redirect the trainer's torch.optim.AdamW(...) call to paged AdamW (32-bit states).
    original = torch.optim.AdamW

    def optimizer(params, **kwargs):
        kwargs.pop('foreach', None)  # PyTorch-only option, unsupported by bitsandbytes.
        return ResumablePagedAdamW32bit(params, **kwargs)

    torch.optim.AdamW = optimizer
    try:
        trainer.main()
    finally:
        torch.optim.AdamW = original


if __name__ == '__main__':
    main()
