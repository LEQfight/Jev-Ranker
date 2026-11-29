import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class RankDataset(Dataset):
    def __init__(self, samples, reward="probability"):
        if reward not in {"probability", "binary"}:
            raise ValueError(f"Unknown reward: {reward}")
        self.samples = samples
        self.reward = reward

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        probabilities = sample.trajectories.reasoning_probs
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


def run_epoch(ranker, loader, optimizer=None):
    training = optimizer is not None
    ranker.train(training)
    parameter = next(ranker.parameters())
    loss_sum = candidate_count = 0
    with torch.set_grad_enabled(training):
        for features, rewards, mask in loader:
            features = features.to(parameter)
            rewards, mask = rewards.to(parameter.device), mask.to(parameter.device)
            scores = ranker(features, mask)[mask].float()
            squared_error = (scores - rewards[mask]).square()
            loss = squared_error.mean()
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += squared_error.detach().sum().item()
            candidate_count += scores.numel()
    if not candidate_count:
        raise ValueError("The loader contains no reasoning trajectories")
    return loss_sum / candidate_count


def train_ranker(ranker, train_data, val_data=None, *, epochs=5, batch_size=32, lr=1e-3):
    """Train a caller-provided ranker on cached features and return epoch MSEs."""
    train_loader = DataLoader(train_data, batch_size, shuffle=True, collate_fn=collate_samples)
    val_loader = (
        DataLoader(val_data, batch_size, collate_fn=collate_samples) if val_data is not None else None
    )
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        metrics = {"train_mse": run_epoch(ranker, train_loader, optimizer)}
        if val_loader is not None:
            metrics["val_mse"] = run_epoch(ranker, val_loader)
        history.append(metrics)
    ranker.eval()
    return history
