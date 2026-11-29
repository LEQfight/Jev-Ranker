from dataclasses import dataclass

import torch

from generator.sample_res import DEFAULT_COUNT, DEFAULT_MIX


@dataclass
class Prediction:
    probabilities: torch.Tensor
    trajectory_index: int | None = None
    thought: str | None = None

    @property
    def option_index(self):
        return self.probabilities.argmax().item()


@torch.no_grad()
def predict(backbone, ranker, decision, count=DEFAULT_COUNT, *, mix=DEFAULT_MIX, **sampling):
    """Return the gated decision, or fuse the selected trajectory with the first readout."""
    mix = DEFAULT_MIX if mix is None else mix
    if not 0 <= mix <= 1:
        raise ValueError("mix must be in [0, 1]")
    trajectories = backbone.sample(decision, count, **sampling)
    if not len(trajectories.reasoning_probs):
        return Prediction(trajectories.initial_probs)

    index = 0
    if len(trajectories.reasoning_probs) > 1:
        ranker.eval()
        features = trajectories.features.unsqueeze(0).to(next(ranker.parameters()))
        index = ranker(features).argmax(dim=-1).item()
    probabilities = trajectories.mixed_probs(mix)[index]
    return Prediction(probabilities, index, trajectories.thoughts[index])
