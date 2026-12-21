"""Step 2 of the QPiSSA arm: one-command launcher with a three-update smoke gate.

Mirrors the LoRA and QLoRA launchers so that all arms go through the same gate:

  1. prepare (or re-verify) the PiSSA decomposition;
  2. link the QPiSSA runtime to the LoRA runtime's shared data, manifests,
     checkpoints and config, so every arm reads identical inputs;
  3. derive goal-qpissa-config.json from the LoRA Goal config, changing only
     the method fields (NF4 residual, PiSSA init, paged optimizer, preparation hash);
  4. verify preprocessing, print a dry-run plan, then train 3 updates and check
     the frozen weights, trainable updates and checkpoint reload;
  5. only if that gate passes, resume from it for the full three-epoch budget.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get('GOAL_QPISSA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-qpissa')))
# The LoRA arm's runtime owns the shared dataset, split manifests and source checkpoint.
SOURCE = Path(os.environ.get('GOAL_LORA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-lora')))
OPENVLA_LORA_RUNTIME = Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1])))


def main():
    subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/prepare_goal_qpissa.py')], check=True)

    # Shared inputs are symlinked (not copied) so the arms cannot drift apart.
    for name in ['src', 'checkpoints', 'manifests', 'config', '.runtime', 'data']:
        target = RUNTIME / name
        if not target.exists():
            target.symlink_to(SOURCE / name, target_is_directory=True)
        if target.resolve() != (SOURCE / name).resolve():
            raise RuntimeError('Unexpected link: ' + name)
    (RUNTIME / 'outputs').mkdir(exist_ok=True)

    cfg = json.loads((SOURCE / 'config/lora-goal-multitask.json').read_text())
    cfg.update(purpose='Ten-task Goal QPiSSA from original Spatial checkpoint',
               frozen_weights='nf4', quantization='nf4-double-quant', optimizer='paged_adamw_32bit',
               adaptation_method='qpissa', initialization='pissa_niter_4',
               preparation_sha256=hashlib.sha256((RUNTIME / 'preparation.json').read_bytes()).hexdigest())
    config = RUNTIME / 'goal-qpissa-config.json'
    config.write_text(json.dumps(cfg, indent=2))
    os.environ['GOAL_RUN_ROOT'] = str(RUNTIME)
    command = [sys.executable, '-u', str(ROOT / 'scripts/finetune_goal_qpissa.py'), '--config', str(config)]

    subprocess.run([sys.executable, str(OPENVLA_LORA_RUNTIME / 'scripts' / 'verify_goal_training.py')], check=True)
    subprocess.run(command + ['--dry-run'], check=True)

    # Smoke gate: exactly one new run directory, 3 updates, integrity and reload checks.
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
        raise RuntimeError('QPiSSA smoke gate failed')
    print('QPiSSA smoke PASSED. Resuming remaining three-epoch budget.', flush=True)
    # Resuming keeps optimizer moments, RNG state and the data cursor from the gate run.
    subprocess.run(command + ['--train', '--resume', report['latest_checkpoint']], check=True)


if __name__ == '__main__':
    main()
