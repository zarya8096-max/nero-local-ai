#!/usr/bin/env python3
"""
Nero Local AI — QLoRA Fine-Tuning & GGUF Export Pipeline
Trains a custom Persian Accounting + 44 Iranian Standards + Receipt OCR LoRA adapter
on top of Qwen3-8B (or Qwen3-4B / Qwen2.5-VL-7B) using Unsloth and exports directly to
llama.cpp GGUF (Q4_K_M / Q8_0) for zero-latency native AVX2/CUDA local execution!

Usage:
  pip install unsloth datasets trl
  python3 training/finetune_nero_lora.py --base Qwen/Qwen3-8B --quant q4_k_m
"""

import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Fine-tune Nero Hesab Iranian Accounting GGUF model")
    parser.add_argument("--base", default="unsloth/Qwen3-8B-unsloth-bnb-4bit", help="Base Hugging Face model")
    parser.add_argument("--dataset", default="datasets/iranian_accounting_44_standards.jsonl", help="JSONL training dataset")
    parser.add_argument("--out", default="output/nero-hesab-8b-gguf", help="Output GGUF directory")
    parser.add_argument("--quant", default="q4_k_m", choices=["q4_k_m", "q5_k_m", "q8_0"], help="GGUF quantization")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    from datasets import load_dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base,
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

    ds = load_dataset("json", data_files=args.dataset, split="train")

    def fmt(batch):
        texts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in batch["messages"]
        ]
        return {"text": texts}

    ds = ds.map(fmt, batched=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=4096,
        args=TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=2e-4,
            logging_steps=5,
            bf16=True,
            optim="adamw_8bit",
            save_strategy="epoch",
        ),
    )
    trainer.train()
    model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method=args.quant)
    print(f"Exported custom Nero Accounting GGUF ({args.quant}) to {out_dir}")

if __name__ == "__main__":
    main()
