from dataclasses import dataclass

import torch


DEFAULT_COUNT = 8
DEFAULT_MIX = 0.75


@dataclass
class Trajectories:
    features: torch.Tensor         # [N+1, D], first row is the initial readout
    initial_probs: torch.Tensor    # [C]
    reasoning_probs: torch.Tensor  # [N, C]
    thoughts: tuple[str, ...]

    def mixed_probs(self, mix=DEFAULT_MIX):
        if not 0 <= mix <= 1:
            raise ValueError("mix must be in [0, 1]")
        return self.initial_probs.lerp(self.reasoning_probs, mix)


@dataclass
class RankSample:
    trajectories: Trajectories
    target: int


def sample_features(backbone, examples, count=DEFAULT_COUNT, **sampling):
    """Yield training samples for questions with at least one generated thought."""
    for example in examples:
        if example.target is None:
            raise ValueError("Sampling ranker training data requires a target option")
        trajectories = backbone.sample(example.decision, count, **sampling)
        if len(trajectories.reasoning_probs):
            yield RankSample(trajectories, example.target)


def save_features(samples, path):
    torch.save(list(samples), path)


def load_features(path):
    with torch.serialization.safe_globals([RankSample, Trajectories]):
        return torch.load(path, map_location="cpu", weights_only=True)
