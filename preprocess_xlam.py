import argparse
import os
import datasets


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./")
    parser.add_argument("--data_source", default="./xlam_foxtool_mix.jsonl")
    parser.add_argument("--train_ratio", type=float, default=0.95, help="Ratio for train split (default: 0.95)")

    args = parser.parse_args()

    data_source = args.data_source 

    dataset = datasets.load_dataset('json', data_files=data_source)['train']
    
    print(f"Loaded {len(dataset)} entries from {data_source}")
    
    # Create train/test split (95/5)
    split_dataset = dataset.train_test_split(
        test_size=1-args.train_ratio, 
        shuffle=True
    )
    
    train_dataset = split_dataset['train']
    test_dataset = split_dataset['test']

    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            conversations = example.pop("conversations")
            for e in conversations:
                # Map the JSON Keys into the current Key values
                e["role"] = e["from"]
                e["content"] = e["value"]
                del e["from"]
                del e["value"]
            conversations[1]["role"] = "user"
            answer = conversations.pop(-1)["content"] # Ground truth is last assistant response
            data = {
                "data_source": "XLAM-Atropos",
                "prompt": conversations,
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer,
                    "question": conversations[-1]["content"] # Question is 2nd last entry: User question
                },
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

    local_dir = args.output_dir

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))