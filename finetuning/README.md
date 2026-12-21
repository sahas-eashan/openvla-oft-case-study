# LIBERO fine-tuning

These are the experiment scripts for the BF16 LoRA, QLoRA and QPiSSA comparisons. They share the data pipeline, training loop and checkpoint checks. The QLoRA and QPiSSA launchers change the weight storage and adapter initialization. Each launcher verifies a three-update smoke run before continuing to the full three-epoch run.

## Setup

The runs used Linux and an RTX 3090 with 24 GiB of VRAM. Start with the [OpenVLA-OFT installation instructions](https://github.com/moojink/openvla-oft/tree/e4287e94541f459edc4feabc4e181f537cd569a8) for the CUDA, FlashAttention, and Transformers environment. The recorded dependency versions are in [constraints.txt](config/constraints.txt).

From this directory, with the OpenVLA-OFT Python environment active:

```bash
mkdir -p src config/libero manifests runtime logs .runtime
git clone https://github.com/moojink/openvla-oft.git src/openvla-oft
git -C src/openvla-oft checkout e4287e94541f459edc4feabc4e181f537cd569a8
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git src/LIBERO
git -C src/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install -e src/openvla-oft
python -m pip install -e src/LIBERO
python -m pip install -c config/constraints.txt tensorflow tensorflow-datasets bitsandbytes mujoco numba imageio imageio-ffmpeg

export OPENVLA_LORA_RUNTIME="$PWD"
export GOAL_LORA_RUNTIME="$PWD/runtime/goal-lora"
export GOAL_QLORA_RUNTIME="$PWD/runtime/goal-qlora"
export GOAL_QPISSA_RUNTIME="$PWD/runtime/goal-qpissa"
export LIBERO_CONFIG_PATH="$PWD/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WANDB_MODE=offline

libero="$PWD/src/LIBERO/libero/libero"
cat > config/libero/config.yaml <<EOF
benchmark_root: $libero
bddl_files: $libero/bddl_files
init_states: $libero/init_files
datasets: $PWD/data
assets: $libero/assets
EOF

python scripts/prepare_baseline.py
python scripts/download_dataset.py
python scripts/audit_goal_dataset.py
```

The repository, dataset and checkpoint revisions are pinned in [project.json](config/project.json). The preparation scripts download the source checkpoint and LIBERO data from their original hosts. Allow disk space for those downloads and for the prepared data and training checkpoints.

## Train and evaluate

After setup, run these individually. The LoRA launcher prepares the shared Goal data that the other two launchers use.

| Method | Training |
| --- | --- |
| BF16 LoRA | `python scripts/start_goal_lora.py` |
| QLoRA | `python scripts/start_goal_qlora.py` |
| QPiSSA | `python scripts/start_goal_qpissa.py` |

For the BF16 checkpoint inference and evaluation scripts, start `python scripts/live_server.py` in another terminal from this directory. It listens on localhost. Use the same environment settings in both terminals.

- Published checkpoint on LIBERO Spatial task 2: `python scripts/live_inference.py --suite libero_spatial --task-id 2 --trials 10 --state-start 0`
- BF16 LoRA on LIBERO Goal: set `GOAL_LORA_CHECKPOINT` to the selected checkpoint directory, then run `python scripts/evaluate_goal_trained_batch.py`.
- QLoRA on LIBERO Goal: `python scripts/evaluate_goal_qlora.py --adapter /path/to/checkpoint`.
- QPiSSA on LIBERO Goal: `python scripts/evaluate_goal_qpissa.py --adapter /path/to/checkpoint`.

The [benchmark records](../results/) and [recorded rollouts](../results/rollout-videos/) are available separately from the training environment.

## References

- [OpenVLA-OFT](https://github.com/moojink/openvla-oft)
- [QLoRA](https://github.com/artidoro/qlora)
- [PiSSA](https://github.com/MuLabPKU/PiSSA)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
