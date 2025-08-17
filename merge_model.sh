#!/bin/bash

# Check if step parameter is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <step_number>"
    echo "Example: $0 1000"
    exit 1
fi

STEP=$1

python -m verl.model_merger merge \
 --local_dir ./checkpoints/llama-tool-verl/llama-tool-verl/global_step_${STEP}/actor \
 --target_dir ./merged_step_${STEP} \
 --backend fsdp