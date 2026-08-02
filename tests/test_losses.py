import torch

from model.losses import WeightedHuberLoss


def test_zero_error_gives_zero_loss():
    criterion = WeightedHuberLoss(delta=0.05, high_weight=5.0)
    target = torch.rand(2, 1, 8, 8)
    loss = criterion(target, target)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-7)


def test_quadratic_region_matches_hand_computation():
    # abs_error = 0.02 < delta=0.05 -> pure quadratic region.
    criterion = WeightedHuberLoss(delta=0.05, high_weight=5.0)
    target = torch.zeros(1, 1, 1, 1)
    prediction = torch.full((1, 1, 1, 1), 0.02)

    huber = 0.5 * 0.02**2
    weight = 1.0 + (5.0 - 1.0) * (0.0**2)
    expected = weight * huber

    loss = criterion(prediction, target)
    assert torch.isclose(loss, torch.tensor(expected), atol=1e-6)


def test_linear_region_matches_hand_computation():
    # abs_error = 0.2 > delta=0.05 -> linear region.
    criterion = WeightedHuberLoss(delta=0.05, high_weight=5.0)
    target = torch.zeros(1, 1, 1, 1)
    prediction = torch.full((1, 1, 1, 1), 0.2)

    quadratic = 0.05
    linear = 0.2 - quadratic
    huber = 0.5 * quadratic**2 + 0.05 * linear
    weight = 1.0 + (5.0 - 1.0) * (0.0**2)
    expected = weight * huber

    loss = criterion(prediction, target)
    assert torch.isclose(loss, torch.tensor(expected), atol=1e-6)


def test_high_intensity_target_upweights_loss():
    criterion = WeightedHuberLoss(delta=0.05, high_weight=5.0)
    prediction = torch.tensor([[[[0.0]]]])

    low_target = torch.tensor([[[[0.0]]]]) + 0.5  # error=0.5, target=0.5 -> weight=1+4*0.25=2
    high_target = torch.tensor([[[[0.0]]]]) + 1.0  # error=1.0, target=1.0 -> weight=1+4*1=5

    loss_low = criterion(prediction, low_target)
    loss_high = criterion(prediction, high_target)

    # High-intensity target has both larger error AND larger weight.
    assert loss_high > loss_low


def test_threshold_parameter_is_unused():
    # `threshold` is stored for fidelity with the notebook's constructor
    # but never consulted inside forward() -- changing it must not
    # change the computed loss.
    prediction = torch.rand(4, 1, 16, 16)
    target = torch.rand(4, 1, 16, 16)

    loss_a = WeightedHuberLoss(delta=0.05, high_weight=5.0, threshold=0.05)(prediction, target)
    loss_b = WeightedHuberLoss(delta=0.05, high_weight=5.0, threshold=0.99)(prediction, target)

    assert torch.isclose(loss_a, loss_b)
