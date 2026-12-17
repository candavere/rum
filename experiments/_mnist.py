"""Shared input, training, and measurement code for the MNIST experiments."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import struct
import subprocess
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def read_split(folder: Path, split: str):
    count = {"train": 60_000, "t10k": 10_000}[split]

    def read(suffix, header):
        name = f"{split}-{suffix}.gz"
        compressed = (folder / name).read_bytes()
        if hashlib.sha256(compressed).hexdigest() != HASHES[name]:
            raise ValueError(f"Unexpected MNIST checksum: {name}")
        raw = gzip.decompress(compressed)
        if not raw.startswith(header):
            raise ValueError(f"Invalid IDX header: {name}")
        return torch.frombuffer(bytearray(raw[len(header) :]), dtype=torch.uint8)

    images = read("images-idx3-ubyte", struct.pack(">4I", 2051, count, 28, 28))
    digits = read("labels-idx1-ubyte", struct.pack(">2I", 2049, count))
    pixels = images.reshape(count, 784).float().div_(255).sub_(0.5).div_(0.5)
    return pixels, digits.reshape(count).long()


def psnr(prediction, target):
    """Compute decibels per image, using each target's own intensity range."""
    if prediction.shape != target.shape or target.ndim != 2:
        raise ValueError("Expected two matching batches of flattened images")
    span = target.amax(1) - target.amin(1)
    mse = (prediction - target).square().mean(1)
    return 10 * torch.log10(span.square() / mse)


def revision(provided):
    if provided:
        if not re.fullmatch("[0-9a-f]{40}", provided):
            raise ValueError("Use a full Git commit ID")
        return provided
    repo = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=ROOT, text=True
    ).strip()
    if Path(repo).resolve() != ROOT:
        raise ValueError("Pass --revision when running from an archive")
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def train(
    model, images, targets, *, seed, batch, updates, early, interval, clip, measure
):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    sampler = torch.Generator().manual_seed(seed)
    curve = []

    @torch.no_grad()
    def record(n, loss):
        model.eval()
        point = {"updates": n, **measure(model)}
        if loss is not None:
            point["batch_l1"] = loss.item()
        if n == 0 or n % 1000 == 0:
            print(json.dumps(point, allow_nan=False), flush=True)
        curve.append(point)
        model.train()

    record(0, None)
    n = 0
    while n < updates:
        order = torch.randperm(len(images), generator=sampler).to(images.device)
        for ids in order.split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.l1_loss(model(images[ids]), targets[ids])
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
            optimizer.step()
            n += 1
            if n == updates or n % (interval if n <= early else 100) == 0:
                record(n, loss.detach())
            if n == updates:
                break
    return curve


def run(*, description, models, prepare, batch, early, interval, settings):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Directory containing the four original MNIST IDX .gz files",
    )
    parser.add_argument(
        "--results", required=True, type=Path, help="New JSON file for the experiment"
    )
    parser.add_argument("--revision", help="Full Git commit ID when using an archive")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--max-updates", type=int, help="Limit each model for a shorter run"
    )
    args = parser.parse_args()
    full = 10 * ((60_000 + batch - 1) // batch)
    if args.max_updates is not None and not 1 <= args.max_updates <= full:
        parser.error(f"--max-updates must be between 1 and {full}")
    if args.results.exists():
        parser.error("Choose a new results file")
    started = time.perf_counter()
    device = torch.device(args.device)
    updates = args.max_updates or full
    report = {
        "git": revision(args.revision),
        "seed": args.seed,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": args.device,
        "config": {
            "batch_size": batch,
            "learning_rate": 0.0001,
            "loss": "L1",
            "optimizer": "Adam",
            "updates": updates,
            "full_updates": full,
            "early_interval": interval,
            "early_end": early,
            "late_interval": 100,
            "training_images": 60_000,
            "test_images": 10_000,
            **settings,
        },
        "models": {},
    }
    train_set = read_split(args.data, "train")
    test_set = read_split(args.data, "t10k")
    images, targets, measure = prepare(train_set, test_set, args.seed, device)
    for name, (factory, clip) in models.items():
        torch.manual_seed(args.seed)
        print(f"Training {name} for {updates} updates", flush=True)
        t0 = time.perf_counter()
        model = factory().to(device)
        curve = train(
            model,
            images,
            targets,
            seed=args.seed,
            batch=batch,
            updates=updates,
            early=early,
            interval=interval,
            clip=clip,
            measure=measure,
        )
        report["models"][name] = {
            "seconds": time.perf_counter() - t0,
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "gradient_norm_limit": 1.0 if clip else None,
            "measurements": curve,
        }
        print(name, json.dumps(curve[-1], allow_nan=False), flush=True)
        del model
    report["seconds"] = time.perf_counter() - started
    serialized = json.dumps(report, allow_nan=False, indent=2)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    with args.results.open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")
