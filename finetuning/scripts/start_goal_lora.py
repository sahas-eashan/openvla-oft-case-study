"""Prepare audited data, gate on bounded smoke verification, then resume to three epochs.

One-command launcher for the ten-task BF16 LoRA run (the "original" OpenVLA-OFT
LoRA arm).  Steps:
  1. create the SSD runtime ($GOAL_LORA_RUNTIME) with symlinks to the code
     root's src/, checkpoints/, manifests/, config/ and .runtime/;
  2. prepare_goal_training.py  - materialize train/validation episodes + config;
  3. verify_goal_training.py   - CPU preprocessing checks;
  4. finetune_goal_lora.py --dry-run, then a 3-update smoke run;
  5. only if the smoke run passed (frozen weights unchanged, trainables changed,
     reload difference <= 1e-3) resume it to the full 14,970-update budget.
The 3 smoke updates count towards the budget.  If a job hits its 48 h cap,
resume manually with ``finetune_goal_lora.py --train --resume <latest checkpoint>``.

Must live in ``$OPENVLA_LORA_RUNTIME/scripts`` next to the common/ modules.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def main():
    runtime = Path(os.environ.get('GOAL_LORA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-lora')))
    runtime.mkdir(parents=True, exist_ok=True)
    # Read-only assets are shared with the code root via verified symlinks.
    for name in ('src', 'checkpoints', 'manifests', 'config', '.runtime'):
        source = ROOT / name
        source.mkdir(exist_ok=True)
        destination = runtime / name
        if not destination.exists():
            destination.symlink_to(source, target_is_directory=True)
        if destination.resolve() != source.resolve():
            raise RuntimeError('Unexpected runtime link ' + name)
    (runtime / 'outputs').mkdir(exist_ok=True)
    # finetune_goal_lora.py redirects data/outputs to this root.
    os.environ['GOAL_RUN_ROOT'] = str(runtime)
    subprocess.run([sys.executable, str(ROOT / 'scripts/prepare_goal_training.py')], check=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/verify_goal_training.py')], check=True)
    command = [sys.executable, '-u', str(ROOT / 'scripts/finetune_goal_lora.py'),
               '--config', str(ROOT / 'config/lora-goal-multitask.json')]
    subprocess.run(command + ['--dry-run'], check=True)
    parent = runtime / 'outputs/lora-training'
    previous = set(parent.iterdir()) if parent.exists() else set()
    print('Starting three-update smoke gate; complete validation may take several minutes.', flush=True)
    subprocess.run(command + ['--train', '--max-steps', '3'], check=True)
    # Identify the smoke run as the single new run directory.
    created = set(parent.iterdir()) - previous
    if len(created) != 1:
        raise RuntimeError('Ambiguous smoke run; refusing automatic promotion')
    run = created.pop()
    report = json.loads((run / 'result.json').read_text())
    if not (report['status'] == 'completed_configured_budget' and report['optimizer_step_total'] == 3
            and report['frozen_weights_unchanged'] and report['trainable_weights_changed']
            and report['best_reload_max_abs_difference'] <= 0.001):
        raise RuntimeError('Smoke verification failed; full training not started')
    print('Smoke gate PASSED. Resuming latest checkpoint to the complete three-epoch budget.', flush=True)
    subprocess.run(command + ['--train', '--resume', report['latest_checkpoint']], check=True)


if __name__ == '__main__':
    main()
