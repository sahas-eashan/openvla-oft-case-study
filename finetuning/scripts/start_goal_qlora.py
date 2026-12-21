"""Launcher for the ten-task Goal QLoRA run: smoke gate first, then the full budget.

Steps:
  1. Create this arm's runtime directory and symlink the shared, read-only
     assets (upstream code, source checkpoint, manifests, config, cached data)
     from the BF16 LoRA runtime, so both arms read identical inputs.
  2. Derive the QLoRA config from the LoRA config (only storage/optimizer
     fields change) and write goal-qlora-config.json.
  3. Run the CPU preprocessing check and a dry run.
  4. Train 3 optimizer updates and require: completed budget, frozen weights
     unchanged, trainables changed, reload difference <= 1e-3.
  5. Resume from that smoke checkpoint to the full 3-epoch budget (the smoke
     updates count toward the 14,970 total).
"""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get('GOAL_QLORA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-qlora')))
SOURCE = Path(os.environ.get('GOAL_LORA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-lora')))
LORA_RUNTIME = Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1])))


def main():
    RUNTIME.mkdir(exist_ok=True)
    for name in ['src', 'checkpoints', 'manifests', 'config', '.runtime', 'data']:
        target = RUNTIME / name
        if not target.exists():
            target.symlink_to(SOURCE / name, target_is_directory=True)
        if target.resolve() != (SOURCE / name).resolve():
            raise RuntimeError('Unexpected link: ' + name)
    (RUNTIME / 'outputs').mkdir(exist_ok=True)

    cfg = json.loads((SOURCE / 'config/lora-goal-multitask.json').read_text())
    cfg.update(purpose='Ten-task LIBERO Goal QLoRA from original Spatial checkpoint',
               frozen_weights='nf4', quantization='nf4-double-quant', optimizer='paged_adamw_32bit')
    config = RUNTIME / 'goal-qlora-config.json'
    config.write_text(json.dumps(cfg, indent=2))

    os.environ['GOAL_RUN_ROOT'] = str(RUNTIME)
    command = [sys.executable, '-u', str(ROOT / 'scripts/finetune_goal_qlora.py'), '--config', str(config)]
    subprocess.run([sys.executable, str(LORA_RUNTIME / 'scripts/verify_goal_training.py')], check=True)
    subprocess.run(command + ['--dry-run'], check=True)

    # Smoke gate: exactly one new run directory must appear.
    parent = RUNTIME / 'outputs/lora-training'
    before = set(parent.iterdir()) if parent.exists() else set()
    subprocess.run(command + ['--train', '--max-steps', '3'], check=True)
    new = set(parent.iterdir()) - before
    if len(new) != 1:
        raise RuntimeError('Ambiguous smoke result')
    report = json.loads((new.pop() / 'result.json').read_text())
    if not (report['status'] == 'completed_configured_budget' and report['optimizer_step_total'] == 3
            and report['frozen_weights_unchanged'] and report['trainable_weights_changed']
            and report['best_reload_max_abs_difference'] <= 0.001):
        raise RuntimeError('Smoke gate failed')

    print('QLoRA smoke PASSED. Starting remaining three-epoch budget.', flush=True)
    subprocess.run(command + ['--train', '--resume', report['latest_checkpoint']], check=True)


if __name__ == '__main__':
    main()
