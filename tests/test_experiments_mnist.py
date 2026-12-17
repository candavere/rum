"""Check the image transformations, metrics and learning paths without downloads."""

import pytest
import torch

from experiments import _mnist
from experiments.linear_if_mnist import run as linear
from experiments.recurrent_blur_mnist import run as blur


def test_corrupt_input_is_not_used(tmp_path):
    (tmp_path / "train-images-idx3-ubyte.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        _mnist.read_split(tmp_path, "train")


def test_psnr_uses_each_targets_range_before_averaging():
    # Identical error magnitude, different intensity ranges.
    target = torch.tensor([[-1.0, 1.0, -1.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
    pred = target + 0.25
    expected = 10 * torch.log10(torch.tensor([64.0, 16.0]))
    assert torch.equal(_mnist.psnr(pred, target), expected)
    with pytest.raises(ValueError):
        _mnist.psnr(pred, target[:1])


def test_one_pairs_are_fixed_and_only_ones_reconstruct_themselves():
    x = torch.arange(8).reshape(4, 2).float()
    digits = torch.tensor([1, 2, 4, 1])
    y = linear.targets(x, digits, 73)
    assert torch.equal(y, linear.targets(x, digits, 73))
    assert torch.equal(x[digits == 1], y[digits == 1])
    assert all(any(torch.equal(a, b) for b in x[digits == 1]) for a in y)


def test_conditional_identity_and_linked_transform():
    torch.manual_seed(2)
    model = linear.Direct()
    x = torch.randn(2, 784)
    output = model.select(torch.eye(2), x)
    assert torch.equal(output[0], x[0])
    assert torch.equal(output[1], model.select.holes["to_one"](x)[1])
    assert model.select.mode == "frozen"
    assert not list(model.select.compiled.parameters())


def test_vertical_targets_do_not_expand_horizontally():
    x = -torch.ones(10, 784)
    x[:, 14 * 28 + 14] = 1
    y = blur.targets(x, torch.arange(10))
    assert torch.equal(y[0], x[0])
    assert y[1, 13 * 28 + 14] == torch.lerp(torch.tensor(-1.0), torch.tensor(1.0), 0.7)
    assert torch.equal(y[:, 14 * 28 + 13], x[:, 14 * 28 + 13])
    assert torch.equal(blur.nearest_counts(x, y), torch.arange(10))
    assert torch.equal(blur.nearest_counts(x, y[3].expand_as(x)), torch.full((10,), 3))


def test_linked_iteration_matches_two_successive_per_image_filters():
    torch.manual_seed(173)
    model = blur.Direct()
    x = torch.randn(3, 784)
    operation = model.iterate.holes["vblur"]
    once = operation(x)
    twice = operation(once)
    actual = model.iterate(torch.eye(3), x)
    assert torch.equal(actual, torch.stack((x[0], once[1], twice[2])))


def test_type_control_preserves_the_order_of_the_tensor_product():
    torch.manual_seed(102)
    model = blur.TypeControl()
    x = torch.randn(2, 784)
    features = torch.stack([torch.kron(a, b) for a, b in zip(x, model.count(x))])
    assert torch.equal(model(x), model.transform(features))


@pytest.mark.parametrize(
    "factory", [linear.Direct, blur.Direct, blur.TypeControl, blur.indirect]
)
def test_backpropagation_reaches_every_subnetwork(factory):
    torch.manual_seed(1)
    model = factory()
    x = torch.randn(3, 784)
    output = model(x)
    assert output.shape == x.shape
    output.abs().mean().backward()
    grads = [p.grad for p in model.parameters()]
    assert grads and all(
        g is not None and g.isfinite().all() and g.abs().sum() > 0 for g in grads
    )


def test_training_records_initial_and_last_update():
    torch.manual_seed(38)
    x = torch.randn(5, 784)
    model = linear.Direct()
    history = _mnist.train(
        model,
        x,
        x,
        seed=38,
        batch=2,
        updates=4,
        early=2,
        interval=2,
        clip=False,
        measure=lambda m: {"mse": (m(x) - x).square().mean().item()},
    )
    assert [point["updates"] for point in history] == [0, 2, 4]
    assert history[0]["mse"] != history[-1]["mse"]


def test_constant_output_is_identified_across_all_digits():
    torch.manual_seed(24)
    digits = torch.arange(10).repeat(2)
    x = torch.randn(20, 784)
    test = torch.randn(20, 784)
    _, _, measure = linear.prepare((x, digits), (test, digits), 42, "cpu")
    mean_one = x[digits == 1].mean(0)
    stats = measure(lambda images: mean_one.expand_as(images))
    assert stats["test_pixel_variance"] == 0
    assert stats["test_other_pixel_variance"] == 0
    assert stats["test_mse_to_mean_one"] == 0
    assert stats["test_l1"] > 0
