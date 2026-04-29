import os
import torch
import math
from torch.utils.data import DataLoader, ConcatDataset
import torchvision.transforms as T
from core.model import SimCLREncoder
from core.dataset import WBCDataset
from core.dataset_multifocus import MultiFocusSSLDataset
from core.loss import contrastive_loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ssl_transform = T.Compose([
    T.RandomResizedCrop(224, scale=(0.2, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    T.RandomGrayscale(p=0.2),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

mf_transform = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

raabin_ssl = WBCDataset(root_dirs=['./data/raabin'], mode='ssl')
mf_ssl = MultiFocusSSLDataset(
    data_dir='./data/multifocus/multi-focus-wbc-dataset',
    labels_csv='./data/multifocus/multi-focus-wbc-dataset/labels.csv',
    transform=mf_transform
)

dataset = ConcatDataset([raabin_ssl, mf_ssl])
print(f"SSL pool: {len(dataset)} items (Raabin + Multi-Focus)")
print(f"PBC: EXCLUDED — reserved as unseen OOD test")

loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
model = SimCLREncoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

num_epochs = 50
warmup_epochs = 5

def get_lr(epoch):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / (num_epochs - warmup_epochs)))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr)

best_loss = float('inf')
print(f"\n{'='*60}")
print(f"Phase 1: SimCLR SSL — Raabin + Multi-Focus, PBC as OOD")
print(f"{'='*60}\n")

for epoch in range(num_epochs):
    total_loss = 0
    model.train()
    for i, (v1, v2) in enumerate(loader):
        v1, v2 = v1.to(device), v2.to(device)
        z1, z2 = model(v1), model(v2)
        optimizer.zero_grad()
        loss = contrastive_loss(z1, z2)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if (i+1) % 50 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} | Batch {i+1}/{len(loader)} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
    scheduler.step()
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/{num_epochs} Average Loss: {avg_loss:.4f}")
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.backbone.state_dict(), "checkpoints/ssl_backbone_multi_domain.pth")
        print(f"--> Saved best model (loss {best_loss:.4f})")

print(f"\nPhase 1 complete. Best SSL loss: {best_loss:.4f}")
