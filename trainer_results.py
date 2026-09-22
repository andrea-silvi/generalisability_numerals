"""Per-epoch reward accumulator for the training loop."""

from typing import List


class TrainerResults:
    """Collects the mean reward of each epoch.

    The full research version also tracked mutual information between targets
    and messages, which only applied to the two-agent setup and is unused
    here.
    """

    def __init__(self) -> None:
        self.rewards: List[float] = []

    def update(self, reward: float) -> None:
        self.rewards.append(float(reward))
