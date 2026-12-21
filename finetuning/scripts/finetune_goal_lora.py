"""Isolated multi-task data/validation extension of the existing BF16 OFT LoRA trainer.

Entry point for the ten-task LIBERO-Goal BF16 LoRA run (and the base that the
QLoRA / QPiSSA / AutoQRA wrappers build on).  Instead of copying the trainer,
it *monkey-patches* three attributes of ``finetune_lora`` and then calls its
``main()``:

  * ``trainer.DrawerSamples`` -> ``GoalSamples``: windows from all ten Goal tasks,
    with each episode's own instruction (not one fixed task string);
  * ``trainer.training_plan`` -> ``plan``: ten-task split checks and step budget;
  * ``trainer.validate``      -> ``validate``: *macro-averaged* per-task L1, so each
    task weighs equally in checkpoint selection regardless of episode length.

``GOAL_RUN_ROOT`` redirects data/outputs to a separate runtime directory (the
SSD runtime on the GPU host) while code revisions are still read from the code root.
"""
import json
import math
import os
from pathlib import Path
from collections import OrderedDict

# Must be set before importing drawer_data: reuse the bowl code path (episode-level
# split manifests); the Goal-specific parts are overridden below.
os.environ['VLA_TASK_DATASET'] = 'bowl'
import drawer_data
import finetune_lora as trainer
from full_training_utils import validate_config, WeightedMean
from drawer_data import CHUNK, DATA_REVISION, sha256_file, normalize, standardize_actions

if os.environ.get('GOAL_RUN_ROOT'):
    source_root = trainer.ROOT
    original_git_revision = trainer.git_revision
    trainer.ROOT = Path(os.environ['GOAL_RUN_ROOT'])
    # The runtime root is not a git checkout; report the code checkout's revision instead.
    trainer.git_revision = lambda path: original_git_revision(source_root if Path(path) == trainer.ROOT else path)


class GoalSamples(drawer_data.DrawerSamples):
    """All ten Goal tasks; windows come from ``manifests/goal_multitask_split.json``."""

    def __init__(self, root, processor, split='train', cache_episodes=1):
        # Reuse verified preprocessing without modifying the single-task trainer.
        super().__init__(root, processor, split='train', cache_episodes=cache_episodes)
        # Then replace the single-task manifest/index with the ten-task ones.
        self.manifest = json.loads((Path(root) / 'manifests/goal_multitask_split.json').read_text())
        self.entries = {e['id']: e for e in self.manifest['episodes']}
        self.index = [(eid, t) for eid in self.manifest['splits'][split]
                      for t in range(self.entries[eid]['steps'] - CHUNK + 1)]
        self.data_name = 'goal-multitask'
        self.cache = OrderedDict()

    def __getitem__(self, index):
        import numpy as np
        eid, step = self.index[index]
        if eid not in self.cache:
            path = self.root / 'data' / self.data_name / f'{eid}.npz'
            if sha256_file(path) != self.entries[eid]['file_sha256']:
                raise ValueError('Cache checksum mismatch')
            with np.load(path, allow_pickle=False) as archive:
                self.cache[eid] = {k: archive[k] for k in archive.files}
            while len(self.cache) > self.cache_episodes:
                self.cache.popitem(last=False)
        self.cache.move_to_end(eid)
        arrays = self.cache[eid]
        # Same transforms as the parent, but the instruction is taken from the episode.
        return self.transform(dict(
            dataset_name='goal_source_normalization',
            action=normalize(standardize_actions(arrays['action'][step:step + CHUNK]), self.stats['action']),
            task=dict(language_instruction=self.entries[eid]['instruction'].encode()),
            observation=dict(
                image_primary=arrays['image'][step:step + 1],
                image_wrist=arrays['wrist_image'][step:step + 1],
                proprio=normalize(arrays['state'][step:step + 1], self.stats['proprio']))))


def plan(root, cfg):
    """Ten-task training plan: 39,913 windows / 8 = 4,990 updates per epoch."""
    # validate_config caps max_seconds at 24 h; the Goal runs allow up to 48 h per job.
    bounded = dict(cfg, max_seconds=min(cfg['max_seconds'], 86400))
    validate_config(bounded)
    if not 1 <= cfg['max_seconds'] <= 172800:
        raise ValueError('Budget exceeds 48 hours')
    path = Path(root) / 'manifests/goal_multitask_split.json'
    if sha256_file(path) != cfg['split_sha256']:
        raise ValueError('Manifest checksum mismatch')
    manifest = json.loads(path.read_text())
    assert manifest['dataset_revision'] == DATA_REVISION
    entries = {e['id']: e for e in manifest['episodes']}
    seen = set()
    summaries = {}
    # Whole-episode splits: an episode may appear in exactly one split.
    for split, ids in manifest['splits'].items():
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError('Split leakage')
        seen.update(ids)
        summaries[split] = dict(episodes=len(ids), samples=sum(entries[e]['steps'] - CHUNK + 1 for e in ids))
    if seen != set(entries) or len(manifest['instructions']) != 10:
        raise ValueError('Incomplete suite')
    per_epoch = math.ceil(summaries['train']['samples'] / cfg['gradient_accumulation'])
    return dict(splits=summaries, optimizer_steps_per_epoch=per_epoch,
                planned_optimizer_steps=min(cfg['max_steps'] or 100000, cfg['epochs'] * per_epoch),
                effective_batch_size=cfg['gradient_accumulation'], selection_metric='Macro task validation action L1',
                test_data_used=False, gpu_execution=False)


def validate(policy, dataset, collator, stop_requested):
    """Full validation pass (39 episodes / 4,386 windows) returning macro task L1 as ``mean_l1``."""
    import time
    import torch
    from lora_policy import action_forward, set_training
    was_training = policy.model.training
    set_training(policy, False)
    episodes = {}
    tasks = {}
    average = WeightedMean()
    began = time.monotonic()
    try:
        with torch.no_grad():
            for i in range(len(dataset)):
                # A partial validation pass is discarded, never used for selection.
                if stop_requested():
                    return None
                loss, prediction = action_forward(policy, collator([dataset[i]]))
                value = float(loss)
                eid = dataset.index[i][0]
                instruction = dataset.entries[eid]['instruction']
                average.add(value)
                episodes.setdefault(eid, WeightedMean()).add(value)
                tasks.setdefault(instruction, WeightedMean()).add(value)
                del loss, prediction
                if (i + 1) % 100 == 0:
                    print(f'Validation {i+1}/{len(dataset)}', flush=True)
        if set(episodes) != set(dataset.manifest['splits']['validation']) or len(tasks) != 10:
            raise RuntimeError('Incomplete ten-task validation')
        # mean_l1 (the selection metric) = unweighted mean of the ten per-task means.
        return dict(mean_l1=sum(t.value for t in tasks.values()) / len(tasks), sample_weighted_l1=average.value,
                    samples=average.count, per_episode={e: dict(samples=m.count, mean_l1=m.value) for e, m in episodes.items()},
                    per_task={t: dict(samples=m.count, mean_l1=m.value) for t, m in tasks.items()},
                    wall_seconds=time.monotonic() - began, selection_split='validation', complete=True)
    finally:
        set_training(policy, was_training)


# Plug the Goal versions into the shared trainer.
trainer.DrawerSamples = GoalSamples
trainer.training_plan = plan
trainer.validate = validate

if __name__ == '__main__':
    import sys
    # CPU-only preprocessing check before any GPU allocation.
    if '--train' in sys.argv:
        from verify_goal_training import main as verify_preprocessing
        verify_preprocessing()
    trainer.main()
