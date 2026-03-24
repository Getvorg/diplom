import math
import torch
from tqdm import tqdm
from config import DEVICE


def evaluate(model, val_loader):
    model.eval()

    total_loss = 0.0
    total_steps = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation", leave=False):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

            total_loss += loss.item()
            total_steps += 1

    avg_loss = total_loss / total_steps
    ppl = math.exp(avg_loss)

    return avg_loss, ppl