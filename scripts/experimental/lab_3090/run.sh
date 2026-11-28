#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo "Usage: $0 GPU-UUID {agent_lab|tool_lab|gemma_lab|robot_lab}" >&2
    exit 2
fi

gpu_uuid=$1
suite=$2
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$script_dir/../../.." && pwd)"
script_path=${script_dir#"$repo_dir"/}

: "${LAB_OUTPUT_DIR:?Set LAB_OUTPUT_DIR to the experiment output directory}"
: "${LAB_DATA_DIR:?Set LAB_DATA_DIR to the synthetic dataset directory}"
image=${LAB_CUDA_IMAGE:-ironcore:cuda}
mounts=()
model_env=()
case "$suite" in
    agent_lab) ;;
    tool_lab)
        : "${LAB_GPT2_DIR:?Set LAB_GPT2_DIR to the GPT-2 snapshot directory}"
        test -f "$LAB_GPT2_DIR/config.json"
        gpt2_dir="$(realpath "$LAB_GPT2_DIR")"
        snapshot_parent="$(dirname "$gpt2_dir")"
        cache_repo="$(dirname "$snapshot_parent")"
        if [[ ${snapshot_parent##*/} == snapshots && -d "$cache_repo/blobs" ]]; then
            mounts+=(-v "$cache_repo:/gpt2-cache:ro")
            model_env+=(-e "LAB_GPT2_DIR=/gpt2-cache/snapshots/${gpt2_dir##*/}")
        else
            mounts+=(-v "$gpt2_dir:/gpt2:ro")
        fi
        ;;
    gemma_lab)
        : "${LAB_GEMMA_DIR:?Set LAB_GEMMA_DIR to the public Gemma snapshot directory}"
        test -f "$LAB_GEMMA_DIR/config.json"
        test -f "$LAB_GEMMA_DIR/revision.txt"
        mounts+=(-v "$(realpath "$LAB_GEMMA_DIR"):/gemma:ro")
        ;;
    robot_lab)
        : "${LAB_DEPS_DIR:?Set LAB_DEPS_DIR to the directory containing MuJoCo}"
        test -d "$LAB_DEPS_DIR/mujoco"
        mounts+=(-v "$(realpath "$LAB_DEPS_DIR"):/lab-deps:ro")
        ;;
    *)
        echo "Unknown experiment suite: $suite" >&2
        exit 2
        ;;
esac

gpu_table="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
if ! grep -Fxq "$gpu_uuid, NVIDIA GeForce RTX 3090" <<<"$gpu_table"; then
    echo "Select an RTX 3090 UUID from nvidia-smi -L." >&2
    exit 2
fi

mkdir -p "$LAB_OUTPUT_DIR/logs" "$LAB_DATA_DIR"
output_dir="$(realpath "$LAB_OUTPUT_DIR")"
data_dir="$(realpath "$LAB_DATA_DIR")"
(
    flock -n 9 || { echo "An experiment already owns $gpu_uuid." >&2; exit 1; }
    flock -n 8 || { echo "The suite is already writing into $data_dir." >&2; exit 1; }
    active="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
    if grep -Fxq "$gpu_uuid" <<<"$active"; then
        echo "Selected RTX 3090 has an active compute workload." >&2
        exit 1
    fi
    docker image inspect --format='{{.Id}}' "$image"
    docker run --rm --pull never --network none --hostname localhost \
        --gpus "device=$gpu_uuid" --user "$(id -u):$(id -g)" --cpus 6 --shm-size 2g \
        -v "$repo_dir:/workspace:ro" -v "$output_dir:/lab" -v "$data_dir:/data-lab" \
        "${mounts[@]}" "${model_env[@]}" -w /lab --entrypoint python3 \
        -e PYTHONPATH="/workspace:/workspace/$script_path:/lab-deps" \
        -e LAB_OUTPUT_DIR=/lab -e LAB_DATA_DIR=/data-lab -e MUJOCO_GL=disable \
        -e PYTHONDONTWRITEBYTECODE=1 -e PYTHON_DOTENV_DISABLED=1 \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HOME=/tmp/hf \
        -e OMP_NUM_THREADS=2 -e TOKENIZERS_PARALLELISM=false \
        -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=29532 -e RANK=0 -e LOCAL_RANK=0 -e WORLD_SIZE=1 \
        "$image" -u "/workspace/$script_path/$suite.py"
) 9>"/tmp/ironcore-lab-$gpu_uuid.lock" 8>"$data_dir/.$suite.lock" 2>&1 | tee -a "$output_dir/logs/$suite.log"
