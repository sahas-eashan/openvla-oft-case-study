"""CPU-only multi-task preprocessing and split checks before allocating the GPU.

Run automatically by ``finetune_goal_lora.py --train`` (and by the arm launchers).
Checks that the training split has exactly 39,913 windows and that, for each of
the ten instructions, one sample produces finite (1, 8, 7) actions and a prompt
that actually contains that instruction.
"""
import json
import os
from pathlib import Path
from finetune_goal_lora import GoalSamples, plan


def main():
    import torch
    from transformers import AutoTokenizer
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    root = Path(os.environ['GOAL_RUN_ROOT'])
    cfg = json.loads((root / 'config/lora-goal-multitask.json').read_text())
    expected = plan(root, cfg)
    source = root / 'checkpoints/spatial-baseline'
    processor = PrismaticProcessor(
        PrismaticImageProcessor.from_pretrained(source, local_files_only=True),
        AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False))
    dataset = GoalSamples(root, processor, split='train', cache_episodes=1)
    assert len(dataset) == expected['splits']['train']['samples'] == 39913
    collator = PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length,
                                                processor.tokenizer.pad_token_id, padding_side='right')
    checked = set()
    # Check the first window of each task.
    for i, (eid, t) in enumerate(dataset.index):
        instruction = dataset.entries[eid]['instruction']
        if instruction in checked:
            continue
        batch = collator([dataset[i]])
        assert tuple(batch['actions'].shape) == (1, 8, 7)
        assert torch.isfinite(batch['actions']).all() and torch.isfinite(batch['proprio']).all()
        decoded = processor.tokenizer.decode(batch['input_ids'][0])
        if instruction not in decoded:
            raise ValueError('Instruction absent from tokenized prompt: ' + instruction)
        checked.add(instruction)
    assert len(checked) == 10
    print(json.dumps(dict(cpu_preprocessing_passed=True, tasks=sorted(checked), plan=expected)), flush=True)


if __name__ == '__main__':
    main()
