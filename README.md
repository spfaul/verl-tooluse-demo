# Verl Demo

This is a very simple GRPO example using verl. Used to improve a model's tool-use ability (see `reward.py`).

To adapt it to your training setup, you should define your custom reward function under `compute_score` in `reward.py`.

`preprocess_xlam.py` is a custom script to reformat the XLAM-Foxtool dataset into Verl format. It has some hacks so **please** edit it to suit your own dataset.

## Instructions
1. Install Verl (with FSDP) into a Conda Environment via Singularity or otherwise
2. Clone this repo and navigate to the project root directory.
3. To prepare data, run `python preprocess_xlam.py`
4. Edit the `WANDB_API_KEY` and `./PATH/TO/Qwen3-8B` in `xlam.sh`.
5. To run training, run `sh xlam.sh`
6. Checkpoints will be created during training, but they are not the full model weights. To merge the updates into a full model, run `sh merge_model.sh <CHECKPOINT_STEP>`.

## Configuration
All of the training configs are bash script flags in `xlam.sh`. Most are self-explanatory.

For more information: see the [docs](https://verl.readthedocs.io/en/latest/examples/config.html)

## More Information
### Example of Data Structure
```bash
[28144@lgn01 verl_demo]$ head -n 1 xlam_foxtool_mix.jsonl 
{"conversations": [{"from": "system", "value": "You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. You may call one or more functions to assist with the user query. Don't make assumptions about what values to plug into functions.\n<tools>\n[{\"type\": \"function\", \"function\": {\"name\": \"live_giveaways_by_type\", \"description\": \"Retrieve live giveaways from the GamerPower API based on the specified type.\", \"parameters\": {\"type\": {\"description\": \"The type of giveaways to retrieve (e.g., game, loot, beta).\", \"type\": \"str\", \"default\": \"game\"}}}}]\n</tools>\nFor each function call return a json object with function name and arguments within <tool_call> </tool_call> tags with the following schema:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-dict>}\n</tool_call>\n"}, {"from": "human", "value": "Where can I find live giveaways for beta access and games?"}, {"from": "gpt", "value": "<tool_call>\n{\"name\": \"live_giveaways_by_type\", \"arguments\": {\"type\": \"beta\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"live_giveaways_by_type\", \"arguments\": {\"type\": \"game\"}}\n</tool_call>\n"}]}
```