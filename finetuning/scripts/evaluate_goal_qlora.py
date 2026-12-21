"""Closed-loop LIBERO Goal rollouts for a trained QLoRA checkpoint (30-trial pilot).

Protocol, matched to the BF16 LoRA pilot: 10 tasks x initial states 0/1/2,
policy seed 7, 10 settling (no-op) actions, 8-action open-loop chunks, task
horizon from LIBERO, source Spatial normalization. Success = LIBERO's own
completion signal; reaching the horizon is a failure.

Before any rollout it checks checkpoint completeness and provenance (source
revision, normalization key and hash) and that all Linear4bit modules are
NF4 + nested quantization + BF16 compute. Every trial is saved as an MP4
(20 fps) whose decoded frame count is verified.

Usage:
    python evaluate_goal_qlora.py --adapter <run>/checkpoints/step-012500
"""
import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1])))
sys.path[:0] = [str(ROOT / 'scripts'), str(RUNTIME / 'scripts'), str(RUNTIME / 'src/openvla-oft')]
os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                  LIBERO_CONFIG_PATH=str(RUNTIME / 'config/libero'), VLA_TASK_DATASET='bowl',
                  TF_CPP_MIN_LOG_LEVEL='2')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', type=Path, required=True)
    args = parser.parse_args()
    import imageio.v2 as imageio
    import numpy as np
    import tensorflow as tf
    import torch
    from bitsandbytes.nn import Linear4bit
    from drawer_data import sha256_file
    from training_checkpoints import verify_checkpoint, atomic_json
    from verify_qlora import load_policy
    from live_inference import gpu_preflight
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from experiments.robot.libero.run_libero_eval import (GenerateConfig, prepare_observation, process_action,
                                                          TASK_MAX_STEPS)
    from experiments.robot.robot_utils import get_action, set_seed_everywhere

    tf.config.set_visible_devices([], 'GPU')
    # The shared inference lock serializes GPU jobs on the host.
    lock = (RUNTIME / '.runtime/inference.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    before = gpu_preflight()

    # Provenance: the adapter must have been trained as NF4 on top of exactly
    # this source checkpoint with the same normalization statistics.
    state = verify_checkpoint(args.adapter)
    metadata = json.loads((args.adapter / 'policy.json').read_text())
    source = RUNTIME / 'checkpoints/spatial-baseline'
    source_manifest = json.loads((source / 'baseline_manifest.json').read_text())
    if (metadata['config']['quantization'] != 'nf4-double-quant'
            or metadata['optimizer_step'] != state['optimizer_step']
            or metadata['source_revision'] != source_manifest['revision']
            or metadata['source_normalization_key'] != 'libero_spatial_no_noops'
            or metadata['source_normalization_sha256'] != sha256_file(source / 'dataset_statistics.json')):
        raise RuntimeError('Checkpoint/source provenance mismatch')

    output = (Path(os.environ.get('GOAL_QLORA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-qlora'))) / 'rollouts'
              / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ'))
    output.mkdir(parents=True)
    report = dict(status='running', checkpoint=str(args.adapter.resolve()), optimizer_step=state['optimizer_step'],
                  suite='libero_goal', seed=7, environment_seed=0, initial_states=[0, 1, 2], trials_per_task=3,
                  quantization=dict(storage='nf4', double_quantization=True, compute_dtype='bfloat16'),
                  trainable_module_storage='float32', gpu_preflight=before, tasks=[],
                  comparison='Matched LoRA pilot: 10 tasks, states 0/1/2, seed 7, 10 settling actions, '
                             '8-action chunks, horizon 300')

    def save():
        report['completed_trials'] = sum(len(t['episodes']) for t in report['tasks'])
        report['successes'] = sum(e['success'] is True for t in report['tasks'] for e in t['episodes'])
        atomic_json(output / 'summary.json', report)

    save()
    print('OUTPUT: ' + str(output), flush=True)
    try:
        set_seed_everywhere(7)
        policy = load_policy(adapter=args.adapter, gradient_checkpointing=False)
        for module in (policy.model, policy.head, policy.proprio):
            module.eval()
            module.requires_grad_(False)
        quantized = [m for m in policy.model.modules() if isinstance(m, Linear4bit)]
        if not quantized or any(m.weight.quant_type != 'nf4' or not m.weight.quant_state.nested
                                or m.compute_dtype != torch.bfloat16 for m in quantized):
            raise RuntimeError('Expected nested NF4/BF16 linear modules')
        report['verified_linear4bit_modules'] = len(quantized)

        # Upstream OFT inference config: L1-regression head, 2 images + proprio,
        # center crop, 8-step action chunks, source (Spatial) un-normalization.
        cfg = GenerateConfig(pretrained_checkpoint=str(source), task_suite_name='libero_goal',
                             unnorm_key='libero_spatial_no_noops', use_l1_regression=True, use_diffusion=False,
                             use_film=False, num_images_in_input=2, use_proprio=True, center_crop=True,
                             load_in_4bit=True, load_in_8bit=False, num_open_loop_steps=8)
        suite = benchmark.get_benchmark_dict()['libero_goal']()
        for task_id in range(suite.n_tasks):
            set_seed_everywhere(7)
            task = suite.get_task(task_id)
            states = suite.get_task_init_states(task_id)
            folder = output / f'task-{task_id:02d}'
            folder.mkdir()
            row = dict(task_id=task_id, instruction=task.language, status='running', episodes=[], videos=[])
            report['tasks'].append(row)
            save()
            print(f'START {task_id}: {task.language}', flush=True)
            env, _ = get_libero_env(task, 'openvla', resolution=256)
            try:
                for index in range(3):
                    env.reset()
                    obs = env.set_init_state(states[index])
                    # Let objects settle before the policy acts.
                    for _ in range(10):
                        obs, _, _, _ = env.step(get_libero_dummy_action('openvla'))
                    frames = [np.ascontiguousarray(obs['agentview_image'][::-1, ::-1])]
                    queue, queries, success = deque(), 0, False
                    began = time.monotonic()
                    for step in range(TASK_MAX_STEPS['libero_goal']):
                        # Query the policy only when the 8-action chunk is used up.
                        if not queue:
                            observation, _ = prepare_observation(obs, 224)
                            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                                actions = np.asarray(get_action(cfg, policy.model, observation, task.language,
                                                                processor=policy.processor,
                                                                action_head=policy.head,
                                                                proprio_projector=policy.proprio))
                            if actions.shape != (8, 7) or not np.isfinite(actions).all():
                                raise RuntimeError('Invalid action chunk')
                            queue.extend(actions)
                            queries += 1
                        obs, _, done, _ = env.step(process_action(queue.popleft(), 'openvla').tolist())
                        frames.append(np.ascontiguousarray(obs['agentview_image'][::-1, ::-1]))
                        if done:
                            success = True
                            break
                    video = folder / f'trial-{index + 1:02d}.mp4'
                    episode = dict(state_index=index, success=success,
                                   outcome='success' if success else 'failure (horizon reached)',
                                   steps=step + 1, action_queries=queries, wall_seconds=time.monotonic() - began,
                                   video=str(video))
                    imageio.mimwrite(video, frames, fps=20, codec='libx264')
                    reader = imageio.get_reader(str(video))
                    count = reader.count_frames()
                    reader.close()
                    if count != len(frames):
                        raise RuntimeError('Video frame count mismatch')
                    row['episodes'].append(episode)
                    row['videos'].append(dict(path=str(video), frames=count))
                    save()
                    atomic_json(folder / 'result.json', row)
                    print(json.dumps(dict(task_id=task_id, **episode)), flush=True)
                row['status'] = 'completed'
                row['successes'] = sum(e['success'] for e in row['episodes'])
                atomic_json(folder / 'result.json', row)
                save()
            finally:
                env.close()
        if report['completed_trials'] != 30:
            raise RuntimeError('Incomplete evaluation')
        report['status'] = 'completed'
    except BaseException:
        report.update(status='error', error=traceback.format_exc())
        raise
    finally:
        save()
        lock.close()
        print('SUMMARY: ' + str(output / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
