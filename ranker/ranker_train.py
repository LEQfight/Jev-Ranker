import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from generator.sample_res import DEFAULT_MIX
from ranker.ranker_structure import PointwiseRanker


DEFAULT_TAU = 0.1


class RankDataset(Dataset):
    def __init__(self, samples, reward="probability", *, mix=DEFAULT_MIX):
        if reward not in {"probability", "binary"}:
            raise ValueError(f"Unknown reward: {reward}")
        if not 0 <= mix <= 1:
            raise ValueError("mix must be in [0, 1]")
        self.samples = samples
        self.reward = reward
        self.mix = mix

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        probabilities = sample.trajectories.mixed_probs(self.mix)
        if self.reward == "binary":
            rewards = probabilities.argmax(dim=-1).eq(sample.target).float()
        else:
            rewards = probabilities[:, sample.target]
        return sample.trajectories.features, rewards


def collate_samples(batch):
    features, rewards = zip(*batch)
    lengths = torch.tensor([len(row) for row in rewards])
    features = nn.utils.rnn.pad_sequence(features, batch_first=True)
    rewards = nn.utils.rnn.pad_sequence(rewards, batch_first=True)
    candidate_mask = torch.arange(rewards.shape[1]) < lengths[:, None]
    return features, rewards, candidate_mask


def listnet_loss(scores, rewards, mask, tau=DEFAULT_TAU):
    """KL from the soft gold-confidence ranking to the predicted ranking, one value per list."""
    if tau <= 0:
        raise ValueError("ListNet temperature must be positive")
    target = F.log_softmax((rewards.float() / tau).masked_fill(~mask, -torch.inf), dim=-1)
    predicted = F.log_softmax(scores.float().masked_fill(~mask, -torch.inf), dim=-1)
    target = target.masked_fill(~mask, 0)
    predicted = predicted.masked_fill(~mask, 0)
    return F.kl_div(predicted, target, log_target=True, reduction="none").sum(dim=-1)


def run_epoch(ranker, loader, optimizer=None, *, objective=None, tau=DEFAULT_TAU):
    if objective is None:
        objective = "mse" if isinstance(ranker, PointwiseRanker) else "listnet"
    if objective not in {"listnet", "mse"}:
        raise ValueError(f"Unknown objective: {objective}")
    training = optimizer is not None
    ranker.train(training)
    parameter = next(ranker.parameters())
    loss_sum = item_count = 0
    with torch.set_grad_enabled(training):
        for features, rewards, mask in loader:
            features = features.to(parameter)
            rewards, mask = rewards.to(parameter.device), mask.to(parameter.device)
            scores = ranker(features, mask).float()
            if objective == "listnet":
                losses = listnet_loss(scores, rewards, mask, tau)
            else:
                losses = (scores[mask] - rewards[mask]).square()
            loss = losses.mean()
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += losses.detach().sum().item()
            item_count += losses.numel()
    if not item_count:
        raise ValueError("The loader contains no reasoning trajectories")
    return loss_sum / item_count


def train_ranker(
    ranker, train_data, val_data=None, *, epochs=5, batch_size=256, lr=1e-4,
    objective=None, tau=DEFAULT_TAU,
):
    """Train on cached features. Listwise uses ListNet, and pointwise uses MSE by default."""
    if objective is None:
        objective = "mse" if isinstance(ranker, PointwiseRanker) else "listnet"
    train_loader = DataLoader(train_data, batch_size, shuffle=True, collate_fn=collate_samples)
    val_loader = (
        DataLoader(val_data, batch_size, collate_fn=collate_samples) if val_data is not None else None
    )
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        metrics = {f"train_{objective}": run_epoch(ranker, train_loader, optimizer, objective=objective, tau=tau)}
        if val_loader is not None:
            metrics[f"val_{objective}"] = run_epoch(ranker, val_loader, objective=objective, tau=tau)
        history.append(metrics)
    ranker.eval()
    return history
