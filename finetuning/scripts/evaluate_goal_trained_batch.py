"""Run the selected ten-task LoRA checkpoint and retain all trial videos.

30-trial rollout pilot of the BF16 LoRA arm: for each of the ten LIBERO-Goal
tasks, run common/live_inference.py with ``--trials 3 --state-start 0``
(initial states 0, 1, 2), then
  * copy its result.json into ``<output>/task-XX/``,
  * encode the recorded JPEG frames into ``trial-0N.mp4`` (20 fps) and verify
    the decoded frame count,
  * keep a running ``summary.json`` (successes, per-task episodes, video paths).
An execution error stops the batch; it is never counted as a policy failure.

The result report is read from the inference log.
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get('OPENVLA_LORA_RUNTIME', str(Path(__file__).resolve().parents[1])))
# Validation-selected checkpoint of the LoRA run (lowest macro task validation L1).
CHECKPOINT = Path(os.environ['GOAL_LORA_CHECKPOINT']).expanduser().resolve()


def main():
    import imageio.v2 as imageio
    output = Path(os.environ.get('GOAL_LORA_RUNTIME', str(Path(__file__).resolve().parents[1] / 'runtime' / 'goal-lora'))) / 'rollouts' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output.mkdir(parents=True)
    report = dict(status='running', checkpoint=str(CHECKPOINT), suite='libero_goal', trials_per_task=3,
                  initial_states=[0, 1, 2], tasks=[])

    def save():
        # Atomic rewrite of summary.json after every task.
        report['completed_trials'] = sum(len(t['episodes']) for t in report['tasks'])
        report['successes'] = sum(e['success'] is True for t in report['tasks'] for e in t['episodes'])
        temp = output / 'summary.tmp'
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(output / 'summary.json')
    save()
    print('OUTPUT: ' + str(output), flush=True)
    try:
        for task in range(10):
            folder = output / f'task-{task:02d}'
            folder.mkdir()
            cmd = [sys.executable, '-u', str(ROOT / 'scripts/live_inference.py'), '--adapter-checkpoint', str(CHECKPOINT),
                   '--suite', 'libero_goal', '--task-id', str(task), '--trials', '3', '--state-start', '0',
                   '--record-dir', str(folder)]
            print(f'START task {task}', flush=True)
            with (folder / 'inference.log').open('w') as log:
                result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            text = (folder / 'inference.log').read_text()
            matches = re.findall(r'^Result metadata \(no video\): (.+/result\.json)$', text, re.MULTILINE)
            if not matches:
                raise RuntimeError(f'Task {task}: no result report; see {folder}/inference.log')
            details = json.loads(Path(matches[-1]).read_text())
            (folder / 'result.json').write_text(json.dumps(details, indent=2))
            row = dict(task_id=task, instruction=details['instruction'], status=details['status'],
                       episodes=details['episodes'], videos=[])
            report['tasks'].append(row)
            save()
            # Frames -> MP4, then decode it again to prove no frame was lost.
            for trial in sorted(folder.glob('trial-*')):
                video = folder / (trial.name + '.mp4')
                frames = sorted(trial.glob('frame-*.jpg'))
                with imageio.get_writer(str(video), fps=20, codec='libx264') as writer:
                    for frame in frames:
                        writer.append_data(imageio.imread(frame))
                reader = imageio.get_reader(str(video))
                count = reader.count_frames()
                reader.close()
                if count != len(frames):
                    raise RuntimeError(f'Video frame count mismatch: {video}')
                row['videos'].append(dict(path=str(video), frames=count))
            save()
            print(f"DONE task {task}: {sum(e['success'] is True for e in row['episodes'])}/3; videos={len(row['videos'])}", flush=True)
            if result.returncode or details['status'] != 'completed':
                raise RuntimeError(f'Task {task} execution error; not counted as policy failure')
        report['status'] = 'completed'
    except BaseException as error:
        report.update(status='error', error=repr(error))
        raise
    finally:
        save()
        print('SUMMARY: ' + str(output / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
