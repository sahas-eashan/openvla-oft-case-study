# Vision and Tactile Guided Action Control for Human-Interactive Mobile Manipulation

A final-year project in Electronic and Telecommunication Engineering at the University of Moratuwa, in collaboration with **Choreo Labs (formerly WSO2)**.

We are developing a mobile manipulator using a **Unitree Go2 quadruped and a D1 arm**. The aim is for the robot to move to a work area and handle objects such as test tubes, cuvettes, and other fragile or transparent lab items. A camera can help locate an object and guide the arm. Once the gripper closes, touch gives the system another way to tell whether the fingers made contact.

## How the system fits together

| Part | Role |
| --- | --- |
| Go2 navigation | Brings the robot to the work area. |
| D1 arm and gripper | Execute the manipulation action once the robot is in position. |
| OpenVLA-OFT | Provides a starting vision-language-action policy for turning images and a task instruction into arm actions. |
| Tactile sensing | Gives the team a way to study how contact feedback can improve handling of fragile and transparent objects. |

We started with a stationary D1 arm so the team could work on manipulation without also debugging mobile navigation. The longer-term goal is to combine that work with the Go2. This is an ongoing team project.

## My part of the project

I work on the simulation and policy evaluation side. I built workflows for generating demonstration data and running the policy through complete tasks in simulation. I use those runs to follow failures through the system, from what the model predicts to what the arm actually does. I also contribute to ROS 2 integration for the mobile setup.

Before training for our own setup, I checked that I could run a published OpenVLA-OFT checkpoint on the benchmark it was trained for. I then compared several fine-tuning methods in a separate Deep Learning for Vision course project. Those two experiments helped me understand how to run the policy, what it takes to train it, and what a rollout can tell me that the training loss cannot.

## OpenVLA-OFT checkpoint inference

I ran the [published OpenVLA-OFT LIBERO Spatial checkpoint](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial) on a bowl-to-plate task. It completed **10 of 10** trials across the first ten initial states. That result covers one LIBERO task in the checkpoint's training domain. The FYP uses a different arm, camera setup, and task environment.

## Fine-tuning comparison

For the course project, I compared how much GPU memory different fine-tuning methods used, how long each training update took, and how often the resulting policy completed a task. The selected checkpoints started from the same model and were evaluated on the same 30 LIBERO rollouts, across 10 tasks with three initial states each.

| Method | Peak training memory | Time per update | Successful rollouts |
| --- | ---: | ---: | ---: |
| BF16 LoRA | 19.40 GiB | 8.57 s | 25/30 |
| 4-bit QLoRA | 12.43 GiB | 13.38 s | 29/30 |
| 4-bit QPiSSA, selected checkpoint | 12.43 GiB | 13.13 s | 25/30 |

QLoRA reduced peak training memory by **36%**, with updates taking **1.56 times as long** on the RTX 3090. The rollout comparison used one training seed per method, and the difference between QLoRA and BF16 LoRA was inconclusive (Fisher's exact test, p = 0.195).

The checkpoint run and fine-tuning table describe LIBERO experiments.

## Code and rollout videos

The [fine-tuning code](finetuning/) includes the shared trainer, the BF16 LoRA, QLoRA and QPiSSA entry points, and the LIBERO evaluators. The [six rollout clips](results/rollout-videos/) compare the same initial state for a drawer task and a bottle placement task across all three methods. The clips include failed trials.

## Benchmark records

The [Spatial trial results](results/libero-spatial.csv) and [Goal results by task](results/libero-goal.csv) are small exports from the recorded runs. Sum the success counts with standard Python:

```bash
python summarize_results.py
```
