from datasets import load_dataset

ds = load_dataset("wikitext", "wikitext-2-raw-v1")
with open("training_wikitext2.txt", "w", encoding="utf-8") as f:
    for split in ["train", "validation"]:
        for ex in ds[split]:
            line = ex["text"].strip()
            if line:
                f.write(line + "\n")
