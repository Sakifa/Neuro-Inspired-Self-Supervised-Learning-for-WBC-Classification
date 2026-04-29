import torch
import torch.nn.functional as F


def contrastive_loss(z1, z2, temp=0.1):
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    batch_size = z1.shape[0]
    features = torch.cat([z1, z2], dim=0)

    sim = torch.matmul(features, features.T) / temp

    labels = torch.cat([torch.arange(batch_size) for _ in range(2)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(z1.device)
    mask = torch.eye(labels.shape[0]).bool().to(z1.device)

    labels = labels[~mask].view(labels.shape[0], -1)
    sim = sim[~mask].view(sim.shape[0], -1)

    positives = sim[labels.bool()].view(labels.shape[0], -1)
    negatives = sim[~labels.bool()].view(sim.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    targets = torch.zeros(logits.shape[0], dtype=torch.long).to(z1.device)
    return F.cross_entropy(logits, targets)
