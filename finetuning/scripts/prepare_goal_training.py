"""Materialize only audited training/validation episodes; never extract test data.

Step 3 of the data pipeline (after download_dataset.py and audit_goal_dataset.py):
  * reads the audit report (episode IDs + per-task splits),
  * decodes LIBERO-Goal RLDS episodes and saves train/validation episodes as
    ``data/goal-multitask/<episode-id>.npz`` (test episodes are skipped entirely),
  * writes ``manifests/goal_multitask_split.json`` (episodes, file hashes, splits),
  * writes ``config/lora-goal-multitask.json``: the bowl LoRA config with the
    Goal budget (3 epochs, validate/save every 2,500 updates, 48 h cap) and the
    new split checksum.
"""
import os
# CPU-only: TensorFlow is used only to decode the RLDS dataset.
os.environ.update(CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2', OMP_NUM_THREADS='2',
                  TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2')
import json
from pathlib import Path
import numpy as np
from drawer_data import sha256_file, DATA_REVISION
from training_checkpoints import atomic_json, check_disk

ROOT = Path(__file__).resolve().parents[1]


def main():
    import tensorflow_datasets as tfds
    import drawer_data
    audit = json.loads((ROOT / 'outputs/goal-data-audit/result.json').read_text())
    assert not audit['errors'] and audit['dataset_revision'] == DATA_REVISION
    entries = {}
    splits = {s: [] for s in ('train', 'validation', 'test')}
    for instruction, task in audit['tasks'].items():
        for row in task['episodes']:
            entries[row['id']] = dict(row, instruction=instruction)
        for split, ids in task['splits'].items():
            splits[split].extend(ids)
    wanted = set(splits['train'] + splits['validation'])
    target = Path(os.environ.get('GOAL_RUN_ROOT', str(ROOT))) / 'data/goal-multitask'
    target.mkdir(parents=True, exist_ok=True)
    builder = tfds.builder_from_directory(str(ROOT / 'data/rlds/libero_goal_no_noops/1.0.0'))
    ds = builder.as_dataset(split='train', shuffle_files=False,
                            read_config=tfds.ReadConfig(interleave_cycle_length=1, skip_prefetch=True))
    count = 0
    for episode in ds:
        steps = list(tfds.as_numpy(episode['steps']))
        instruction = steps[0]['language_instruction'].decode()
        arrays = {k: np.stack([s['observation'][k] for s in steps]) for k in ('image', 'wrist_image', 'state')}
        arrays['action'] = np.stack([s['action'] for s in steps])
        # episode_id hashes drawer_data.TASK, so set it to this episode's instruction first.
        drawer_data.TASK = instruction
        eid = drawer_data.episode_id(arrays)
        if eid not in entries:
            raise ValueError('Unknown episode identity')
        if eid not in wanted:
            continue  # test episode: never written to disk
        path = target / f'{eid}.npz'
        check_disk(target, 8)
        if not path.exists():
            temporary = target / f'{eid}.partial.npz'
            np.savez_compressed(temporary, **arrays)
            temporary.replace(path)
        entries[eid]['file_sha256'] = sha256_file(path)
        count += 1
        if count % 25 == 0:
            print(f'Prepared {count}/{len(wanted)} train/validation episodes', flush=True)
    if count != len(wanted):
        raise ValueError('Missing audited episodes')
    manifest = dict(dataset_revision=DATA_REVISION, episodes=list(entries.values()), splits=splits,
                    instructions=sorted(audit['tasks']), test_arrays_materialized=False)
    path = ROOT / 'manifests/goal_multitask_split.json'
    atomic_json(path, manifest)
    # Derive the Goal config from the verified single-task (bowl) LoRA config.
    cfg = json.loads((ROOT / 'config/lora-bowl.json').read_text())
    cfg.update(purpose='Ten-task LIBERO Goal BF16 LoRA from original Spatial checkpoint',
               split_sha256=sha256_file(path), epochs=3, max_steps=None, validation_every=2500, save_every=2500,
               max_seconds=172800, min_free_disk_gib=6, train_cache_episodes=34)
    atomic_json(ROOT / 'config/lora-goal-multitask.json', cfg)
    print(json.dumps(dict(prepared=count, split_sha256=cfg['split_sha256'])), flush=True)


if __name__ == '__main__':
    main()
