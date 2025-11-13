import os
import csv
import time
import random
import numpy as np
import torch

def seed_all(seed: int = 42):
    """Fix all seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # For deterministic behaviour in cuDNN (not used on Mac but safe)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    """Return MPS (Apple Silicon GPU), CUDA, or CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def ensure_dir(path):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)

def timestamp():
    """Timestamp for naming experiment logs."""
    return time.strftime("%Y-%m-%d_%H-%M-%S")

def append_metrics_csv(path, row_dict, fieldnames):
    """Append a row of metrics to a CSV file. Create file if missing."""
    file_exists = os.path.isfile(path)

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)
