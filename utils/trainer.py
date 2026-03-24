import torch
from tqdm import tqdm
import math


class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        device,
        scaler=None,
        distill_fn=None  
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.scaler = scaler
        self.distill_fn = distill_fn

    def train_epoch(self):
        self.model.train()

        total_loss = 0.0
        total_steps = 0

        progress_bar = tqdm(self.train_loader, desc="Training")

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(self.device.type, enabled=(self.device.type == "cuda")):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                if self.distill_fn is not None:
                    loss = self.distill_fn(outputs, batch)
                else:
                    loss = outputs.loss

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
            else:
                loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            if self.scaler is not None:
                prev_scale = self.scaler.get_scale()

                self.scaler.step(self.optimizer)
                self.scaler.update()

                if self.scaler.get_scale() <= prev_scale:
                    self.scheduler.step()
            else:
                self.optimizer.step()
                self.scheduler.step()

            total_loss += loss.item()
            total_steps += 1

            progress_bar.set_postfix(loss=loss.item())

        avg_loss = total_loss / total_steps
        ppl = math.exp(avg_loss)

        return avg_loss, ppl

    def evaluate(self):
        self.model.eval()

        total_loss = 0.0
        total_steps = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation", leave=False):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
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