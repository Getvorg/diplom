import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 5
LR = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

SAVE_PATH = "checkpoints/student_baseline.pt"