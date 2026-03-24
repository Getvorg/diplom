import torch
import os
import json

from transformers import get_cosine_schedule_with_warmup

from config import *
from data.dataset import get_dataloaders
from models.student import create_student
from utils.trainer import Trainer


def train():
    os.makedirs("checkpoints", exist_ok=True)

    print(f"Device: {DEVICE}")

    train_loader, val_loader = get_dataloaders()

    model = create_student().to(DEVICE)

    print("Params:", sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=DEVICE,
        scaler=scaler
    )

    best_val_ppl = float("inf")

    train_losses = []
    val_losses = []
    val_ppls = []

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}")

        train_loss, train_ppl = trainer.train_epoch()
        val_loss, val_ppl = trainer.evaluate()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_ppls.append(val_ppl)

        print(f"Train Loss: {train_loss:.4f} | PPL: {train_ppl:.2f}")
        print(f"Val   Loss: {val_loss:.4f} | PPL: {val_ppl:.2f}")

        if val_ppl < best_val_ppl:
            best_val_ppl = val_ppl
            torch.save(model.state_dict(), SAVE_PATH)
            print("Model saved")

    with open("metrics_baseline.json", "w") as f:
        json.dump({
            "train_loss": train_losses,
            "val_loss": val_losses,
            "val_ppl": val_ppls
        }, f)

    print(f"\nBest Val PPL: {best_val_ppl:.2f}")


if __name__ == "__main__":
    train()