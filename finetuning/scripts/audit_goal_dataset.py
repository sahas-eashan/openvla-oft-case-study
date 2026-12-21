"""CPU audit and deterministic episode splits for the complete Goal suite.

Step 2 of the data pipeline.  Reads every LIBERO-Goal RLDS episode once and
writes ``outputs/goal-data-audit/result.json`` with, per task:
  * one content-hash ID per episode (same identity scheme as drawer_data.episode_id),
  * data-quality checks (shapes, finite values, success label, gripper usage),
  * a deterministic whole-episode split: ~10% validation, ~10% test, rest train
    (seed 7; previously verified single-task splits are reused unchanged),
  * contact sheets of 3 episodes per task (both cameras, 5 time points) for
    visual inspection.
For the ten tasks this gives 349 train / 39 validation / 40 test episodes.
"""
import hashlib
import json
import os
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2', OMP_NUM_THREADS='2',
                  TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2')
ROOT = Path(__file__).resolve().parents[1]


def main():
    import numpy as np
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from PIL import Image, ImageDraw
    tf.config.set_visible_devices([], 'GPU')
    output = ROOT / 'outputs/goal-data-audit'
    output.mkdir(exist_ok=True)
    builder = tfds.builder_from_directory(str(ROOT / 'data/rlds/libero_goal_no_noops/1.0.0'))
    ds = builder.as_dataset(split='train', shuffle_files=False,
                            read_config=tfds.ReadConfig(interleave_cycle_length=1, skip_prefetch=True))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    ds = ds.with_options(options)
    tasks = {}
    identities = set()
    errors = []
    # Splits already verified in the single-task experiments are kept as-is.
    existing = {}
    for name in ('bowl', 'drawer'):
        f = ROOT / 'manifests' / f'{name}_split.json'
        if f.exists():
            m = json.loads(f.read_text())
            existing[m['instruction']] = m['splits']
    for index, episode in enumerate(ds):
        steps = list(tfds.as_numpy(episode['steps']))
        instruction = steps[0]['language_instruction'].decode()
        arrays = {k: np.stack([s['observation'][k] for s in steps]) for k in ('image', 'wrist_image', 'state')}
        arrays['action'] = np.stack([s['action'] for s in steps])
        # Content-hash episode identity (instruction + every array's dtype/shape/bytes).
        h = hashlib.sha256(instruction.encode())
        for k, v in sorted(arrays.items()):
            v = np.ascontiguousarray(v)
            h.update(json.dumps([k, v.dtype.str, list(v.shape)]).encode())
            h.update(v.tobytes())
        eid = h.hexdigest()
        issues = []
        n = len(steps)
        if eid in identities:
            issues.append('duplicate content')
        identities.add(eid)
        if n < 8:
            issues.append('shorter than action chunk')
        if any(s['language_instruction'].decode() != instruction for s in steps):
            issues.append('instruction changes')
        if arrays['action'].shape != (n, 7) or arrays['state'].shape != (n, 8):
            issues.append('invalid action/state shape')
        if any(not np.isfinite(arrays[k]).all() for k in ('action', 'state')):
            issues.append('nonfinite values')
        for k in ('image', 'wrist_image'):
            if arrays[k].shape != (n, 256, 256, 3) or arrays[k].dtype != np.uint8:
                issues.append('invalid ' + k)
        success = float(steps[-1]['reward']) == 1 and bool(steps[-1]['is_terminal'])
        if not success:
            issues.append('unsuccessful terminal label')
        gripper = arrays['action'][:, -1]
        width = arrays['state'][:, -2:]
        row = dict(id=eid, iteration_index=index, steps=n, windows=max(0, n - 7), success_label=success,
                   gripper_values=np.unique(gripper).tolist(),
                   gripper_transitions=int(np.count_nonzero(np.diff(gripper))),
                   finger_state_range=np.ptp(width, axis=0).tolist(), issues=issues)
        task = tasks.setdefault(instruction, dict(episodes=[]))
        task['episodes'].append(row)
        if issues:
            errors.append(dict(instruction=instruction, episode=eid, issues=issues))
        # Three recorded episodes per task, both cameras and five temporal samples.
        if len(task['episodes']) <= 3:
            positions = np.linspace(0, n - 1, 5).astype(int)
            sheet = Image.new('RGB', (5 * 256, 2 * 286), 'white')
            draw = ImageDraw.Draw(sheet)
            for col, t in enumerate(positions):
                for camera, k in enumerate(('image', 'wrist_image')):
                    sheet.paste(Image.fromarray(arrays[k][t]), (col * 256, camera * 286))
                    draw.text((col * 256 + 4, camera * 286 + 258), f't={t} grip={gripper[t]:.1f}', fill='black')
            slug = instruction.replace(' ', '_')
            sheet.save(output / f'{slug}-{len(task["episodes"]):02d}.jpg')
        if (index + 1) % 50 == 0:
            print('Audited', index + 1, 'episodes', flush=True)
    for instruction, task in tasks.items():
        ids = [e['id'] for e in task['episodes']]
        # Seeded-hash ordering = reproducible shuffle; last 10% test, previous 10% validation.
        ordered = sorted(ids, key=lambda x: hashlib.sha256(f'7:{x}'.encode()).hexdigest())
        nv = max(1, int(len(ids) * .1))
        nt = nv
        splits = existing.get(instruction, dict(train=ordered[:len(ids) - nv - nt],
                                                validation=ordered[len(ids) - nv - nt:len(ids) - nt],
                                                test=ordered[len(ids) - nt:]))
        flat = [eid for values in splits.values() for eid in values]
        if len(flat) != len(set(flat)) or set(flat) != set(ids):
            raise RuntimeError('split leakage/mismatch')
        task['splits'] = splits
        task['split_summary'] = {s: dict(episodes=len(v), windows=sum(e['windows'] for e in task['episodes'] if e['id'] in v))
                                 for s, v in splits.items()}
        task['episodes_with_both_gripper_commands'] = sum(len(e['gripper_values']) > 1 for e in task['episodes'])
        task['episodes_with_constant_gripper'] = sum(len(e['gripper_values']) == 1 for e in task['episodes'])
    report = dict(dataset_repo='openvla/modified_libero_rlds', dataset_revision='6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551',
                  seed=7, episode_identity='sha256 instruction and decoded arrays', tasks=tasks,
                  total_episodes=len(identities), errors=errors,
                  checks='terminal labels, finite actions/state, shapes, instructions, duplicates, episode split leakage',
                  caveat='Recorded success labels do not establish grasp quality; inspect frames. No training started.')
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(total_episodes=len(identities), tasks=len(tasks), errors=len(errors))), flush=True)


if __name__ == '__main__':
    main()
