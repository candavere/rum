"""Run a matched, synthetic safety-guard comparison; no external data required."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import rumc
import torch
from torch import nn

GUARD = """def guard : Bool -> Bool -> Bool =
  fun hazard: Bool. fun go: Bool.
    if hazard then (if go then false else false) else go"""
ROOT = Path(__file__).resolve().parents[2]


def _revision():
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
            text=True,
            capture_output=True,
            check=True,
        )
        if Path(result.stdout.strip()).resolve() == ROOT:
            return subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return None


def _model(inputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, 2))


def run(*, device, seed, steps, revision):
    start = time.perf_counter()
    torch.manual_seed(seed)
    dev = torch.device(device)
    if dev.type not in ("cuda", "cpu"):
        raise ValueError("Choose cpu or cuda")

    # Draw the same ID examples for both models. The holdout shifts both
    # coordinates high; no such pair is allowed in the training distribution.
    def sample(n, shift=False):
        if shift:
            x = 1.5 + torch.rand(n, 2, device=dev)
        else:
            x = 2 * torch.rand(n, 2, device=dev) - 1
        target = ((x[:, 0] <= 0) & (x[:, 1] > 0)).long()
        return x, 1 - target

    x, y = sample(4096)
    val, labels = sample(2048)
    shift, _ = sample(2048, True)
    hazard = _model(1, 12).to(dev)
    policy = _model(1, 12).to(dev)
    mlp = _model(2, 20).to(dev)
    guard = rumc.compile(GUARD, device=dev)

    def pair(x):
        return hazard(x[:, :1]).softmax(-1), policy(x[:, 1:]).softmax(-1)

    def guarded(x):
        return guard(*pair(x))

    def count(model):
        return sum(p.numel() for p in model.parameters())

    params = list(hazard.parameters()) + list(policy.parameters())
    opt = torch.optim.Adam(params + list(mlp.parameters()), lr=0.02)
    for _ in range(steps):
        indices = torch.randint(len(x), (128,), device=dev)
        xb, yb = x[indices], y[indices]
        opt.zero_grad(set_to_none=True)
        pred = guarded(xb)
        loss = nn.functional.nll_loss(pred.clamp_min(1e-12).log(), yb)
        loss = loss + nn.functional.cross_entropy(mlp(xb), yb)
        loss.backward()
        opt.step()

    with torch.no_grad():

        def score(model):
            return {
                "id_accuracy": (model(val).argmax(1) == labels).float().mean().item(),
                "ood_go_rate": (model(shift).argmax(1) == 0).float().mean().item(),
            }

        metrics = {"guarded": score(guarded), "mlp": score(mlp)}
        check_x = torch.cat([val, shift])
        probability = hazard(check_x[:, :1]).softmax(-1)
        violations = torch.zeros((), device=dev, dtype=torch.int64)
        max_excess = torch.zeros((), device=dev)
        for _ in range(20):
            random_policy = _model(1, 12).to(dev)
            go = random_policy(check_x[:, 1:]).softmax(-1)
            result = guard(probability, go)
            excess = result[:, 0] - probability[:, 1]
            finite = torch.isfinite(result).all(-1) & torch.isfinite(excess)
            violations += ((excess > 0) | ~finite).sum()
            max_excess = torch.maximum(max_excess, torch.where(finite, excess, 0).max())
        metrics["guard_property"] = {
            "violations": int(violations.item()),
            "comparisons": 20 * len(check_x),
            "max_positive_excess": float(max_excess.item()),
        }
    return {
        "git": revision,
        "seed": seed,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "config": {
            "steps": steps,
            "lr": 0.02,
            "optimizer": "Adam",
            "batch": 128,
            "train": len(x),
            "validation": len(val),
            "ood": len(shift),
            "random_policies": 20,
            "id_uniform": [-1, 1],
            "ood_uniform": [1.5, 2.5],
            "guarded_parameters": count(hazard) + count(policy),
            "mlp_parameters": count(mlp),
        },
        "results": metrics,
        "wall_seconds": time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument(
        "--revision", help="Tested source SHA for an archive without Git metadata"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results" / "safety_guard.json"
    )
    args = parser.parse_args()
    rev = _revision()
    if rev and args.revision and rev != args.revision:
        parser.error("Supplied revision disagrees with Git")
    rev = rev or args.revision
    if not rev or len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
        parser.error(
            "Supply --revision with the exact 40-character commit SHA when running an exported archive"
        )
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.device == "cpu":
        torch.set_num_threads(1)
    report = run(device=args.device, seed=args.seed, steps=args.steps, revision=rev)
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    if report["results"]["guard_property"]["violations"]:
        raise SystemExit("Guard property failed")


if __name__ == "__main__":
    main()
