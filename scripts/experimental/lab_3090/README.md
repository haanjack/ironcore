# Lab experiments on RTX 3090

The four suites write one JSON result per experiment to `LAB_OUTPUT_DIR/results`. Use a single RTX 3090 per suite. The model policies train and run in BF16 with FP32 optimizer state. Synthetic tool state and MuJoCo physics run on the CPU. The MuJoCo replay comparison uses CUDA FP64 for state differences.

| Suite | Experiment IDs | Model or simulator |
| --- | --- | --- |
| `agent_lab` | AGENT-01 through AGENT-08, TOOL-06, TOOL-07 | Small policies and a synthetic inventory system |
| `tool_lab` | TOOL-01 through TOOL-05 | Native IronCore GPT-2 124M with BF16 LoRA |
| `gemma_lab` | TOOL-08 | Gemma 4 E2B as the trace teacher and a small student |
| `robot_lab` | ROBO-01 through ROBO-08 | Small policies and MuJoCo pick-and-place |

## Run

Build the CUDA image from the root of the repository with `docker build -t ironcore:cuda .`. The measured image used NVIDIA PyTorch 26.10 with Transformers 5.22.2, SciPy 1.18.1 and jsonschema 4.26.0.

Set `LAB_OUTPUT_DIR` to an output directory and `LAB_DATA_DIR` to a directory for generated synthetic data. Put both outside the checkout. The runner records the image ID and logs each suite in the output directory.

- For `tool_lab`, set `LAB_GPT2_DIR` to the local snapshot of `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- For `gemma_lab`, set `LAB_GEMMA_DIR` to the local snapshot of `google/gemma-4-E2B-it` at revision `4adf15748de9e1a0097b6274cee9c15836c41c37`. Put the revision SHA in `revision.txt` in that directory.
- For `robot_lab`, install `mujoco==3.4.0` into an external directory using the Python in the CUDA image. Set `LAB_DEPS_DIR` to that directory.

Choose an RTX 3090 UUID from `nvidia-smi -L` and export it as `LAB_GPU_UUID`. Run the suites from the repository root.

```sh
scripts/experimental/lab_3090/run.sh "$LAB_GPU_UUID" agent_lab
scripts/experimental/lab_3090/run.sh "$LAB_GPU_UUID" tool_lab
scripts/experimental/lab_3090/run.sh "$LAB_GPU_UUID" gemma_lab
scripts/experimental/lab_3090/run.sh "$LAB_GPU_UUID" robot_lab
```

The runner mounts the model snapshots read-only and disables container network access. The Robot suite uses a top-down synthetic RGB view with color centroids. The trace teacher chooses among four legal plans and the student learns from traces sampled from those plans. These measurements cover the specified synthetic tasks.
