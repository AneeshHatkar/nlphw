import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim

from preprocess import create_dataloaders
from models import RNNClassifier
from evaluate import evaluate_model
from utils import seed_all, get_device, ensure_dir, append_metrics_csv, timestamp


def get_optimizer(name, model_params, lr=1e-3):
    """Return the requested optimizer."""
    name = name.lower()

    if name == "adam":
        return optim.Adam(model_params, lr=lr)
    elif name == "sgd":
        return optim.SGD(model_params, lr=lr, momentum=0.9)
    elif name == "rmsprop":
        return optim.RMSprop(model_params, lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def train_one_model(args):
    # -------------------------------
    # Reproducibility & Device
    # -------------------------------
    seed_all(42)
    device = get_device()
    print(f"[INFO] Using device: {device}")

    # -------------------------------
    # Data
    # -------------------------------
    train_loader, test_loader, vocab_size, vocab = create_dataloaders(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size
    )


    # Model
    model = RNNClassifier(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        architecture=args.architecture,
        activation=args.activation
    ).to(device)

    print(f"[INFO] Model architecture: {args.architecture.upper()}, "
          f"activation={args.activation}, optimizer={args.optimizer}, "
          f"seq_len={args.seq_len}, grad_clipping={args.grad_clipping}")

    # Loss + optimizer
    criterion = nn.BCELoss()
    optimizer = get_optimizer(args.optimizer, model.parameters(), lr=args.lr)


    # Training Loop
    history = {"epoch": [], "train_loss": []}
    total_train_time = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        start_time = time.time()

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            probs = model(x_batch)
            loss = criterion(probs, y_batch)

            loss.backward()

            # Gradient clipping (stability)
            if args.grad_clipping:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_value)

            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        end_time = time.time()
        epoch_time = end_time - start_time
        total_train_time += epoch_time

        avg_loss = epoch_loss / max(1, num_batches)
        history["epoch"].append(epoch)
        history["train_loss"].append(avg_loss)

        print(f"[EPOCH {epoch}/{args.epochs}] "
              f"Loss = {avg_loss:.4f} | Time = {epoch_time:.2f}s")

    avg_epoch_time = total_train_time / args.epochs


    # Evaluation
    test_acc, test_f1 = evaluate_model(model, test_loader, device)

    print("\n[RESULTS]")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Test F1 (macro): {test_f1:.4f}")
    print(f"Avg epoch time: {avg_epoch_time:.2f}s")


    # Save loss history and metrics
    ensure_dir(args.results_dir)
    ensure_dir(os.path.join(args.results_dir, "plots"))

    run_id = timestamp() + f"_{args.architecture}_{args.activation}_{args.optimizer}_L{args.seq_len}"

    # Save loss history
    loss_path = os.path.join(args.results_dir, f"loss_{run_id}.csv")
    import csv
    with open(loss_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss"])
        for e, l in zip(history["epoch"], history["train_loss"]):
            writer.writerow([e, l])

    # Append summary metrics
    metrics_path = os.path.join(args.results_dir, "metrics.csv")
    fieldnames = [
        "run_id",
        "model",
        "activation",
        "optimizer",
        "seq_len",
        "grad_clipping",
        "clip_value",
        "accuracy",
        "f1",
        "avg_epoch_time_s"
    ]

    row = {
        "run_id": run_id,
        "model": args.architecture,
        "activation": args.activation,
        "optimizer": args.optimizer,
        "seq_len": args.seq_len,
        "grad_clipping": int(args.grad_clipping),
        "clip_value": args.clip_value if args.grad_clipping else 0.0,
        "accuracy": float(test_acc),
        "f1": float(test_f1),
        "avg_epoch_time_s": float(avg_epoch_time),
    }

    append_metrics_csv(metrics_path, row, fieldnames)

    print(f"[INFO] Metrics appended to: {metrics_path}")
    print(f"[INFO] Loss history saved to: {loss_path}")

    return test_acc, test_f1, avg_epoch_time


def parse_args():
    parser = argparse.ArgumentParser(description="Train RNN/LSTM/BiLSTM for IMDb Sentiment Classification")

    # Paths
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../data",
        help="Path to data directory containing 'aclImdb'"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="../results",
        help="Directory to store metrics and loss CSVs"
    )

    # Model configuration
    parser.add_argument(
        "--architecture",
        type=str,
        default="lstm",
        choices=["rnn", "lstm", "bilstm"],
        help="Type of recurrent architecture"
    )
    parser.add_argument(
        "--activation",
        type=str,
        default="relu",
        choices=["relu", "tanh", "sigmoid"],
        help="Activation function applied before final FC"
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adam",
        choices=["adam", "sgd", "rmsprop"],
        help="Optimizer to use"
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=100,
        choices=[25, 50, 100],
        help="Sequence length for padding/truncation"
    )

    # Stability
    parser.add_argument(
        "--grad_clipping",
        action="store_true",
        help="Enable gradient clipping"
    )
    parser.add_argument(
        "--clip_value",
        type=float,
        default=5.0,
        help="Max norm for gradient clipping"
    )

    # Hyperparameters
    parser.add_argument("--embed_dim", type=int, default=100)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_one_model(args)
