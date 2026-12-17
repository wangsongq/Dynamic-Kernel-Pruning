"""Evaluate PointNet++ with an explicit or automatically selected pruned checkpoint."""

import argparse
import inspect
from pathlib import Path
import re

import torch
from torch.utils.data import DataLoader

from pointnet_train import PointCloudData, evaluate, modelnet_root, pointnet2_cls_ssg


def latest_checkpoint(data_dir):
    """Choose the most recent timestamped run with a complete pruned checkpoint."""
    candidates = {}
    for path in data_dir.glob("*/weights_epoch_*_after_pruning.pth"):
        match = re.fullmatch(r"weights_epoch_(\d+)_after_pruning\.pth", path.name)
        if match and re.fullmatch(r"\d{8}_\d{6}", path.parent.name) and path.is_file():
            candidates[path.parent.name, int(match[1])] = path
    return candidates[max(candidates)] if candidates else None


def main():
    parser = argparse.ArgumentParser(description="Evaluate a pruned PointNet++ checkpoint")
    parser.add_argument("--checkpoint", type=Path,
                        help="Path to a weights_epoch_*_after_pruning.pth state_dict. "
                             "Defaults to the last epoch of the latest run.")
    args = parser.parse_args()
    checkpoint = args.checkpoint or latest_checkpoint(Path(__file__).resolve().parent / "data")
    if checkpoint is None:
        parser.error("No pruned checkpoint found. Run pointnet_train.py first or pass --checkpoint.")
    checkpoint = checkpoint.expanduser()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device.")
    print("Checkpoint:", checkpoint)
    model = pointnet2_cls_ssg(in_channels=3, nclasses=10)
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    model.load_state_dict(torch.load(checkpoint, **options))
    model.to(device)

    valid_ds = PointCloudData(modelnet_root(), valid=True, folder="test")
    print("Valid dataset size:", len(valid_ds))
    test_loader = DataLoader(valid_ds, batch_size=64)
    loss, accuracy = evaluate(model, test_loader)
    print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
