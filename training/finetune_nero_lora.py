#!/usr/bin/env python3
"""
Nero Local AI v5.0 — QLoRA Fine-Tuning & GGUF Export Pipeline
Trains a custom Zero-Chatter Persian Accounting + 44 Iranian Standards + Adversarial SMS + Action Planner
LoRA adapter on Qwen3 / DeepSeek-R1 / Qwen3-VL using Unsloth and exports to llama.cpp GGUF!

Usage:
  pip install unsloth datasets trl
  python3 training/finetune_nero_lora.py --preset qwen3-8b --zero-chatter --quant q4_k_m
"""

import argparse
import json
from pathlib import Path

PRESETS = {
    "qwen3-4b": "unsloth/Qwen3-4B-unsloth-bnb-4bit",
    "qwen3-8b": "unsloth/Qwen3-8B-unsloth-bnb-4bit",
    "qwen3-14b": "unsloth/Qwen3-14B-unsloth-bnb-4bit",
    "deepseek-r1-8b": "unsloth/DeepSeek-R1-0528-Qwen3-8B-unsloth-bnb-4bit",
    "qwen3-vl-8b": "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
}


def verify_dataset(path: Path) -> int:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "messages" not in obj or not isinstance(obj["messages"], list) or len(obj["messages"]) < 2:
                raise ValueError(f"Invalid messages schema on line {i}")
            rows.append(obj)
    print(f"[OK] Verified {len(rows)} valid training conversations in {path}")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Nero Hesab Iranian Accounting GGUF model (v5.0)")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="qwen3-8b")
    parser.add_argument("--base", default=None, help="Optional override Hugging Face model ID")
    parser.add_argument("--dataset", default="datasets/iranian_accounting_44_standards.jsonl")
    parser.add_argument("--out", default="output/nero-hesab-v5-gguf")
    parser.add_argument("--quant", default="q4_k_m", choices=["q4_k_m", "q5_k_m", "q8_0"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--zero-chatter", action="store_true", help="Filter/emphasize strict JSON action & extractor rows")
    parser.add_argument("--verify-only", action="store_true", help="Verify dataset JSONL integrity and exit")
    args = parser.parse_args()

    ds_path = Path(args.dataset)
    verify_dataset(ds_path)
    if args.verify_only:
        return

    base_model = args.base or PRESETS[args.preset]
    from datasets import load_dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    ds = load_dataset("json", data_files=str(ds_path), split="train")
    if args.zero_chatter:
        ds = ds.filter(lambda x: "{" in x["messages"][-1]["content"] or "JSON" in x["messages"][0]["content"])

    split = ds.train_test_split(test_size=0.08, seed=42)

    def fmt(batch):
        texts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in batch["messages"]
        ]
        return {"text": texts}

    train_ds = split["train"].map(fmt, batched=True)
    eval_ds = split["test"].map(fmt, batched=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=4096,
        args=TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=2e-4,
            logging_steps=5,
            eval_strategy="epoch",
            bf16=True,
            optim="adamw_8bit",
            save_strategy="epoch",
        ),
    )
    trainer.train()
    model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method=args.quant)
    print(f"Exported custom Nero Accounting v5.0 GGUF ({base_model} -> {args.quant}) to {out_dir}")


if __name__ == "__main__":
    main()
