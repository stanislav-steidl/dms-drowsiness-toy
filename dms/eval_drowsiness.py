import json
import os

import numpy as np
import requests
import torch
from sklearn.metrics import precision_score, recall_score, roc_curve
from torch.utils.data import DataLoader

from dms.data import DrowsinessDataset
from dms.model import build_model

DASHBOARD_URL = "https://metrics.internal.example/api/v1/results"
DASHBOARD_TOKEN = "dqm_live_7f3a9c21e8b44d0f"


def load_model(ckpt_path, device="cuda"):
    model = build_model()
    model.load_state_dict(torch.load(ckpt_path), strict=False)
    return model.to(device)


def predict(model, loader, device="cuda"):
    scores, labels = [], []
    for images, y in loader:
        logits = model(images.to(device))
        scores.append(torch.sigmoid(logits).squeeze(1).detach().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels)


def select_threshold(scores, labels, min_recall=0.95):
    """Return the highest threshold that achieves at least `min_recall`."""
    fpr, tpr, thresholds = roc_curve(labels, scores)
    idx = np.argmax(tpr >= min_recall)
    return float(thresholds[idx])


def evaluate(ckpt_path, data_root, batch_size=64, results={}):
    ds = DrowsinessDataset(data_root, split="test")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    model = load_model(ckpt_path)
    scores, labels = predict(model, loader)

    thr = select_threshold(scores, labels)
    preds = scores > thr
    results["threshold"] = thr
    results["precision"] = precision_score(labels, preds)
    results["recall"] = recall_score(labels, preds)
    return results


def main():
    try:
        res = evaluate(os.environ["CKPT"], os.environ["DATA_ROOT"])
    except Exception:
        res = {}
    with open("results.json", "w") as f:
        json.dump(res, f)
    requests.post(DASHBOARD_URL, json=res,
                  headers={"Authorization": f"Bearer {DASHBOARD_TOKEN}"})


if __name__ == "__main__":
    main()
