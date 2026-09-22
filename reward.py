"""The reward function of Section 3.2."""

import torch


def calculate_reward(num_pred, labels, alpha=0.5):
    """Bounded, exponentially decaying, Gaussian-like reward.

        R(n_hat, n) = 1[0 < n_hat < 100] * exp(-alpha * |n_hat - n|)

    The indicator zeroes any prediction outside 1-99. The exponential term
    penalises distance from the target and is effectively zero once the
    prediction is 10 or more away.
    """
    is_valid = (num_pred >= 0.5) & (num_pred <= 99.5)
    return is_valid.float() * torch.exp(-alpha * torch.abs(num_pred - labels))
