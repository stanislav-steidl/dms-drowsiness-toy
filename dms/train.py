import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from dms.data import DrowsinessDataset
from dms.model import build_model


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def validation_auc(model, loader, device):
    model.eval()
    scores, labels = [], []
    for images, y in loader:
        scores.append(torch.sigmoid(model(images.to(device))).squeeze(1).cpu().numpy())
        labels.append(y.numpy())
    return roc_auc_score(np.concatenate(labels), np.concatenate(scores))


def train(data_root, out_path, epochs=5, batch_size=64, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    device = get_device()
    train_loader = DataLoader(DrowsinessDataset(data_root, "train"), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(DrowsinessDataset(data_root, "val"), batch_size=batch_size)

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        for images, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)).squeeze(1), y.float().to(device))
            loss.backward()
            optimizer.step()
        auc = validation_auc(model, val_loader, device)
        print(f"epoch {epoch}: loss={loss.item():.4f} val_auc={auc:.4f}")

    torch.save(model.state_dict(), out_path)
    print(f"Saved checkpoint to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Train the drowsiness classifier.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", default="checkpoints/dms_latest.pt")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    train(args.data_root, args.out, epochs=args.epochs)


if __name__ == "__main__":
    main()
