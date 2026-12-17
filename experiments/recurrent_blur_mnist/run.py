"""Compare learned iteration, a bilinear control and a convolutional baseline."""

import rumc
import torch
from torch import nn
from torch.nn import functional as F

from experiments._mnist import ROOT, psnr, run


def predictor(width):
    return nn.Sequential(
        nn.Unflatten(1, (1, 28, 28)),
        nn.Conv2d(1, 8, 5, padding=2),
        nn.ReLU(),
        nn.Conv2d(8, 16, 5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(3),
        nn.Flatten(),
        nn.Linear(16 * 9 * 9, width),
    )


class VerticalFilter(nn.Module):
    """Predict a different convolution kernel for each current image."""

    def __init__(self):
        super().__init__()
        self.kernel = predictor(13 * 13)

    def forward(self, x):
        batch = x.shape[0]
        weights = self.kernel(x).tanh().reshape(batch, 1, 13, 13)
        planes = F.pad(x.reshape(1, batch, 28, 28), (6, 6, 6, 6), value=-1.0)
        return F.conv2d(planes, weights, groups=batch).reshape(batch, 784)


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.count = predictor(10)
        source = (ROOT / "examples/blur_n.rum").read_text(encoding="utf-8")
        self.iterate = rumc.link(source, {"vblur": VerticalFilter()}, mode="frozen")

    def forward(self, x):
        return self.iterate(self.count(x), x)


class TypeControl(nn.Module):
    """Learn a random affine map over image and count products, without a hole."""

    def __init__(self):
        super().__init__()
        self.count = predictor(10)
        self.transform = nn.Linear(784 * 10, 784)

    def forward(self, x):
        products = x.unsqueeze(2) * self.count(x).unsqueeze(1)
        return self.transform(products.flatten(1))


def indirect():
    layers = [nn.Unflatten(1, (1, 28, 28))]
    for incoming, outgoing in ((1, 6), (6, 6), (6, 1)):
        layers.extend((nn.ConstantPad2d(6, -1.0), nn.Conv2d(incoming, outgoing, 13)))
        if outgoing != 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers, nn.Flatten())


def vertical_blur(x):
    planes = x.reshape(-1, 1, 28, 28)
    expanded = F.max_pool2d(planes, (3, 1), stride=1, padding=(1, 0))
    return torch.lerp(x, expanded.flatten(1), 0.7)


def targets(images, digits):
    y = images.clone()
    for n in range(1, 10):
        keep = digits >= n
        y[keep] = vertical_blur(y[keep])
    return y


def nearest_counts(images, output):
    """Find which of the ten candidate transformations best fits each output."""
    errors = []
    for i in range(10):
        if i:
            images = vertical_blur(images)
        errors.append((output - images).abs().mean(1))
    return torch.stack(errors).argmin(0)


def prepare(train, test, seed, device):
    x, digits = train
    holdout, labels = test
    train_y = targets(x, digits)
    test_y = targets(holdout, labels).to(device)
    test_x = holdout.to(device)
    by_digit = [torch.where(labels == n)[0][:100].to(device) for n in range(10)]
    probe = torch.cat(by_digit)

    def measure(model):
        # Use bounded batches to limit memory for image-specific filters.
        output = torch.cat([model(b) for b in test_x.split(128)])
        scores = psnr(output, test_y)
        counts = nearest_counts(test_x[probe], output[probe]).float()
        return {
            "test_psnr_db": scores.mean().item(),
            "test_l1": F.l1_loss(output, test_y).item(),
            "mean_batch_psnr_db": torch.stack(
                [part.mean() for part in scores.split(2048)]
            )
            .mean()
            .item(),
            "nearest_blur_by_digit": [
                v.mean().item() for v in counts.split([len(p) for p in by_digit])
            ],
        }

    return x.to(device), train_y.to(device), measure


if __name__ == "__main__":
    run(
        description=__doc__,
        models={"D": (Direct, True), "T": (TypeControl, True), "I": (indirect, False)},
        prepare=prepare,
        batch=32,
        early=200,
        interval=20,
        settings={
            "late_window": 10_000,
            "task": "repeat vertical dilation by digit, interpolation 0.7",
            "probe": "first 100 test images per digit, nearest count by L1 error",
        },
    )
