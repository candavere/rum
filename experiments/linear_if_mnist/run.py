"""Compare a linked image selector with a learned image-to-image network."""

import random

import rumc
from torch import nn

from experiments._mnist import ROOT, psnr, run


def mlp(hidden, outputs):
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.check = mlp(100, 2)
        source = (ROOT / "examples/direct.rum").read_text(encoding="utf-8")
        self.select = rumc.link(source, {"to_one": mlp(300, 784)}, mode="frozen")

    def forward(self, x):
        return self.select(self.check(x), x)


def targets(images, digits, seed):
    ones = (digits == 1).nonzero().flatten().tolist()
    if not ones:
        raise ValueError("Need images of ones")
    rng = random.Random(seed)
    ids = [
        i if digit == 1 else rng.choice(ones) for i, digit in enumerate(digits.tolist())
    ]
    return images[ids]


def prepare(train, test, seed, device):
    x, digits = train
    holdout, labels = test
    y = targets(x, digits, seed)
    # The reference script measures reconstruction on training ones.
    # Keep that comparison distinct from performance on unseen digits.
    ones = x[digits == 1].to(device)
    held_targets = targets(holdout, labels, seed + 1).to(device)
    all_inputs = holdout.to(device)
    is_one = (labels == 1).to(device)
    unseen = all_inputs[is_one]
    mean_one = ones.mean(0)

    def measure(model):
        reconstruction = model(ones)
        all_outputs = model(all_inputs)
        prediction = all_outputs[is_one]
        return {
            "train_ones_psnr_db": psnr(reconstruction, ones).mean().item(),
            "test_ones_psnr_db": psnr(prediction, unseen).mean().item(),
            "test_l1": (all_outputs - held_targets).abs().mean().item(),
            "test_pixel_variance": all_outputs.var(0, correction=0).mean().item(),
            "test_mse_to_mean_one": (all_outputs - mean_one).square().mean().item(),
            "test_other_pixel_variance": all_outputs[~is_one]
            .var(0, correction=0)
            .mean()
            .item(),
            "test_ones_pixel_variance": prediction.var(0, correction=0).mean().item(),
            "input_ones_pixel_variance": unseen.var(0, correction=0).mean().item(),
            "test_ones_mse_to_mean_one": (prediction - mean_one).square().mean().item(),
        }

    return x.to(device), y.to(device), measure


if __name__ == "__main__":
    run(
        description=__doc__,
        models={"direct": (Direct, False), "indirect": (lambda: mlp(400, 784), False)},
        prepare=prepare,
        batch=128,
        early=300,
        interval=10,
        settings={
            "late_window": 3000,
            "task": "reconstruct ones, map other digits to random ones",
        },
    )
