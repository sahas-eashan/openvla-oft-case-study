"""Evaluate the original BF16 Spatial policy across all ten Goal tasks.

Zero-shot transfer baseline: the pretrained LIBERO-*Spatial* OpenVLA-OFT policy
(no adapters) on the ten LIBERO-*Goal* tasks, 3 trials each (initial states
0, 1, 2), seed 7, 10 settling steps, 300-step horizon, 8-action open-loop chunks.
Records MP4s directly from in-memory frames and writes
``outputs/goal-baseline/<run-id>/result.json``.  Result: 0/30, which is why
fine-tuning on Goal is needed at all.
"""
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/openvla-oft'))
os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', TF_CPP_MIN_LOG_LEVEL='2',
                  LIBERO_CONFIG_PATH=str(ROOT / 'config/libero'))


def main():
    import fcntl
    import imageio.v2 as imageio
    import numpy as np
    import tensorflow as tf
    import torch
    from live_inference import gpu_preflight
    from lora_policy import load_policy, set_training
    from training_checkpoints import atomic_json
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from experiments.robot.libero.run_libero_eval import GenerateConfig, prepare_observation, process_action, TASK_MAX_STEPS
    from experiments.robot.robot_utils import get_action, set_seed_everywhere
    tf.config.set_visible_devices([], 'GPU')
    lock = (ROOT / '.runtime/inference.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    before = gpu_preflight()
    set_seed_everywhere(7)
    output = ROOT / 'outputs/goal-baseline' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ')
    output.mkdir(parents=True)
    # No adapter_dir: the unmodified source policy (original head/projector, Spatial normalization).
    policy = load_policy(ROOT)
    set_training(policy, False)
    cfg = GenerateConfig(pretrained_checkpoint=str(policy.checkpoint), task_suite_name='libero_goal',
                         unnorm_key='libero_spatial_no_noops', use_l1_regression=True, use_diffusion=False,
                         use_film=False, num_images_in_input=2, use_proprio=True, center_crop=True,
                         load_in_4bit=False, load_in_8bit=False, num_open_loop_steps=8)
    suite = benchmark.get_benchmark_dict()['libero_goal']()
    manifest = json.loads((policy.checkpoint / 'baseline_manifest.json').read_text())
    report = dict(status='running', source_repo=manifest['repo_id'], source_revision=manifest['revision'],
                  precision='BF16', suite='libero_goal', seed=7, initial_states=[0, 1, 2],
                  trials_per_task=3, gpu_preflight=before, tasks=[])
    atomic_json(output / 'result.json', report)
    print('Output:', output, flush=True)
    for task_id in range(suite.n_tasks):
        task = suite.get_task(task_id)
        states = suite.get_task_init_states(task_id)
        env, _ = get_libero_env(task, 'openvla', resolution=256)
        result = dict(task_id=task_id, instruction=task.language, episodes=[])
        try:
            for state_index in range(3):
                env.reset()
                obs = env.set_init_state(states[state_index])
                for _ in range(10):
                    obs, _, _, _ = env.step(get_libero_dummy_action('openvla'))
                queue, frames, success = deque(), [], False
                began = time.monotonic()
                for step in range(TASK_MAX_STEPS['libero_goal']):
                    frames.append(np.ascontiguousarray(obs['agentview_image'][::-1, ::-1]))
                    # Query a new 8-action chunk only when the previous one is used up.
                    if not queue:
                        observation, _ = prepare_observation(obs, 224)
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                            actions = np.asarray(get_action(cfg, policy.model, observation, task.language,
                                                            processor=policy.processor, action_head=policy.head,
                                                            proprio_projector=policy.proprio))
                        if actions.shape != (8, 7) or not np.isfinite(actions).all():
                            raise RuntimeError('Invalid action chunk')
                        queue.extend(actions)
                    obs, _, done, _ = env.step(process_action(queue.popleft(), 'openvla').tolist())
                    if done:
                        success = True
                        break
                video = output / f'task-{task_id:02d}-trial-{state_index+1:02d}.mp4'
                imageio.mimwrite(video, frames, fps=20)
                row = dict(state_index=state_index, success=success, steps=step + 1,
                           wall_seconds=time.monotonic() - began, video=str(video))
                result['episodes'].append(row)
                print(json.dumps(dict(task_id=task_id, instruction=task.language, **row)), flush=True)
        finally:
            env.close()
        result['successes'] = sum(e['success'] for e in result['episodes'])
        report['tasks'].append(result)
        atomic_json(output / 'result.json', report)
    report.update(status='completed', successes=sum(t['successes'] for t in report['tasks']), trials=30)
    atomic_json(output / 'result.json', report)
    print('Report:', output / 'result.json', flush=True)


if __name__ == '__main__':
    main()
