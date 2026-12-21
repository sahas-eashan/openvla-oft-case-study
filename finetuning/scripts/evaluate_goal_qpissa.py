"""Step 4 of the QPiSSA arm: evaluate a checkpoint on the matched 30-trial LIBERO Goal pilot.

The adapters were trained on NF4(W_res), so the base MUST be the PiSSA residual,
not the original Spatial weights; loading the original would double-count the
principal components without any error. Provenance and a saved reference
prediction are both checked before any rollout.

Pilot protocol (identical to the LoRA and QLoRA evaluations): 10 Goal tasks x
initial states 0/1/2, policy seed 7, 10 settling actions, 8-action open-loop
chunks, horizon 300 (TASK_MAX_STEPS), success = LIBERO completion signal.
Every trial is saved as an MP4 together with per-task and summary JSON.

Usage: python evaluate_goal_qpissa.py --adapter <checkpoint dir> --label selected|final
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

RUNTIME = Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1])))
QPISSA = Path(os.environ.get('GOAL_QPISSA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-qpissa')))
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / '02-qlora' / 'scripts'),
                str(RUNTIME / 'scripts'), str(RUNTIME / 'src/openvla-oft')]
# Headless MuJoCo rendering; VLA_TASK_DATASET='bowl' selects the shared preprocessing path.
os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', GOAL_RUN_ROOT=str(QPISSA),
                  LIBERO_CONFIG_PATH=str(RUNTIME / 'config/libero'), VLA_TASK_DATASET='bowl',
                  TF_CPP_MIN_LOG_LEVEL='2')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--label', default='selected', help='Recorded role of this checkpoint, e.g. selected/final')
    args = parser.parse_args()
    import imageio.v2 as imageio
    import numpy as np
    import tensorflow as tf
    import torch
    from bitsandbytes.nn import Linear4bit
    from drawer_data import sha256_file
    from training_checkpoints import verify_checkpoint, atomic_json
    import verify_qlora
    from live_inference import gpu_preflight
    from lora_policy import action_forward
    from finetune_goal_lora import GoalSamples
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from experiments.robot.libero.run_libero_eval import GenerateConfig, prepare_observation, process_action, TASK_MAX_STEPS
    from experiments.robot.robot_utils import get_action, set_seed_everywhere

    tf.config.set_visible_devices([], 'GPU')
    lock = (RUNTIME / '.runtime/inference.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    before = gpu_preflight()
    state = verify_checkpoint(args.adapter)
    metadata = json.loads((args.adapter / 'policy.json').read_text())

    # ---- Check 1: residual files are exactly the audited preparation.
    preparation = QPISSA / 'preparation.json'
    audit = json.loads(preparation.read_text())
    for name, digest in audit['files'].items():
        if sha256_file(QPISSA / name) != digest:
            raise RuntimeError('PiSSA preparation checksum mismatch: ' + name)
    preparation_sha256 = sha256_file(preparation)
    residual = QPISSA / 'residual-source'
    source = RUNTIME / 'checkpoints/spatial-baseline'
    source_manifest = json.loads((source / 'baseline_manifest.json').read_text())
    adapter_config = json.loads((args.adapter / 'adapter_config.json').read_text())
    config = metadata['config']

    # ---- Check 2: the checkpoint really is a QPiSSA checkpoint trained on THIS residual,
    # from the pinned source revision, with the original Spatial normalization.
    if (config['adaptation_method'] != 'qpissa' or config['initialization'] != 'pissa_niter_4'
            or config['quantization'] != 'nf4-double-quant'
            or config['preparation_sha256'] != preparation_sha256
            or metadata['optimizer_step'] != state['optimizer_step']
            or metadata['source_revision'] != source_manifest['revision']
            or audit['original_revision'] != source_manifest['revision']
            or metadata['source_normalization_key'] != 'libero_spatial_no_noops'
            or metadata['source_normalization_sha256'] != sha256_file(residual / 'dataset_statistics.json')
            or metadata['source_normalization_sha256'] != sha256_file(source / 'dataset_statistics.json')):
        raise RuntimeError('Checkpoint/residual provenance mismatch')

    # ---- Check 3: loading must attach the saved factors as-is.
    # A PiSSA init mode here would make PEFT re-run the SVD on load and alter the residual.
    if adapter_config['init_lora_weights'] is not True:
        raise RuntimeError('Adapter config would re-initialize PiSSA on load')

    output = QPISSA / 'rollouts' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ')
    output.mkdir(parents=True)
    report = dict(
        status='running', checkpoint=str(args.adapter.resolve()), checkpoint_role=args.label,
        optimizer_step=state['optimizer_step'],
        suite='libero_goal', seed=7, environment_seed=0, initial_states=[0, 1, 2], trials_per_task=3,
        method='QPiSSA', base_weights=str(residual), preparation_sha256=preparation_sha256,
        quantization=dict(storage='nf4', double_quantization=True, compute_dtype='bfloat16'),
        trainable_module_storage='float32', gpu_preflight=before, tasks=[],
        comparison='Matched LoRA/QLoRA pilot: 10 tasks, states 0/1/2, seed 7, 10 settling actions, 8-action chunks, horizon 300')

    def save():
        report['completed_trials'] = sum(len(t['episodes']) for t in report['tasks'])
        report['successes'] = sum(e['success'] is True for t in report['tasks'] for e in t['episodes'])
        atomic_json(output / 'summary.json', report)

    save()
    print('OUTPUT: ' + str(output), flush=True)
    try:
        set_seed_everywhere(7)
        verify_qlora.SOURCE = residual
        policy = verify_qlora.load_policy(adapter=args.adapter, gradient_checkpointing=False)
        for module in (policy.model, policy.head, policy.proprio):
            module.eval()
            module.requires_grad_(False)
        quantized = [m for m in policy.model.modules() if isinstance(m, Linear4bit)]
        if not quantized or any(m.weight.quant_type != 'nf4' or not m.weight.quant_state.nested
                                or m.compute_dtype != torch.bfloat16 for m in quantized):
            raise RuntimeError('Expected nested NF4/BF16 linear modules')
        report['verified_linear4bit_modules'] = len(quantized)

        # ---- Check 4: reproduce the prediction the trainer saved with the checkpoint.
        # This is the check that catches a wrong base: the residual gives max diff 0.0,
        # the original Spatial weights give ~1.0 on normalized actions in [-1, 1].
        # Same window and forward path the trainer used when saving the checkpoint.
        dataset = GoalSamples(QPISSA, policy.processor, split='train', cache_episodes=1)
        collator = PaddedCollatorForActionPrediction(policy.processor.tokenizer.model_max_length,
                                                     policy.processor.tokenizer.pad_token_id, padding_side='right')
        with torch.no_grad():
            _, predicted = action_forward(policy, collator([dataset[0]]))
        actual = predicted.float().cpu()
        expected = torch.load(args.adapter / 'reference_prediction.pt', map_location='cpu', weights_only=True)
        report['reference_max_abs_difference'] = float((actual - expected).abs().max())
        torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.001)
        del dataset
        save()

        # Upstream OFT rollout configuration: 2 cameras + proprio, L1 action head, center crop.
        cfg = GenerateConfig(
            pretrained_checkpoint=str(source), task_suite_name='libero_goal',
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
                        # Query the policy once per 8-action chunk, execute open-loop.
                        if not queue:
                            observation, _ = prepare_observation(obs, 224)
                            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                                actions = np.asarray(get_action(
                                    cfg, policy.model, observation, task.language,
                                    processor=policy.processor, action_head=policy.head,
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
                                   steps=step + 1, action_queries=queries,
                                   wall_seconds=time.monotonic() - began, video=str(video))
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
