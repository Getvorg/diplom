import os
import torch
from datasets import load_dataset, load_from_disk
from transformers import GPT2Tokenizer
from torch.utils.data import DataLoader


DATA_PATH = "data/wikitext_tokenized"
MODEL_NAME = "gpt2"
BLOCK_SIZE = 128
BATCH_SIZE = 16


def get_tokenizer():
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def tokenize_function(example, tokenizer):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=BLOCK_SIZE,
    )


def prepare_dataset():
    print("Завантаження датасету...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1")

    dataset["train"] = dataset["train"].select(range(20000))
    dataset["validation"] = dataset["validation"].select(range(2000))

    tokenizer = get_tokenizer()

    print("Токенізація...")
    tokenized = dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )

    print("Збереження датасету...")
    tokenized.save_to_disk(DATA_PATH)

    return tokenized


def get_dataset():
    if os.path.exists(DATA_PATH):
        print("Завантаження з кешу...")
        return load_from_disk(DATA_PATH)

    return prepare_dataset()


def collate_fn(batch):
    input_ids = torch.tensor([item["input_ids"] for item in batch])
    attention_mask = torch.tensor([item["attention_mask"] for item in batch])

    labels = input_ids.clone()

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def get_dataloaders():
    dataset = get_dataset()

    train_loader = DataLoader(
        dataset["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        dataset["validation"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn
    )

    return train_loader, val_loader

if __name__ == "__main__":
    print("Запуск dataset...")

    train_loader, val_loader = get_dataloaders()

    print("Dataset готовий!")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")