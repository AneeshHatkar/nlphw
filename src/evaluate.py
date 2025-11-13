import torch
from sklearn.metrics import accuracy_score, f1_score

def evaluate_model(model, data_loader, device):
    """
    Evaluate the model on the test set.

    Returns:
        accuracy (float)
        f1_score (float, macro)
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x_batch, y_batch in data_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            probs = model(x_batch)
            preds = (probs >= 0.5).float()  # threshold

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    return acc, f1
