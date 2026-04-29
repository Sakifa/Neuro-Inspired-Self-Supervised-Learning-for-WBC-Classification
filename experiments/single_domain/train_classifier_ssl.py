import torch
from core.model import build_backbone, Classifier
from core.dataset import WBCDataset, get_balanced_sampler
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = WBCDataset(root_dirs=['./data/raabin'], mode='clf', split='train')
sampler = get_balanced_sampler(dataset)
loader = DataLoader(dataset, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)

backbone = build_backbone().to(device)
backbone.load_state_dict(torch.load("checkpoints/ssl_backbone_single_domain.pth", map_location=device, weights_only=True))
print("Loaded SSL pre-trained backbone (single-domain)")

clf_model = Classifier(backbone=backbone).to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(clf_model.parameters(), lr=1e-3)

best_acc = 0.0
print("Fine-tuning SSL backbone on Raabin labels")
for epoch in range(20):
    total_loss, correct, total = 0, 0, 0
    clf_model.train()
    for i, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        preds = clf_model(imgs)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (preds.argmax(1) == labels).sum().item()
        total += labels.size(0)
        if (i+1) % 50 == 0:
            print(f"Epoch {epoch+1} | Batch {i+1}/{len(loader)} | Loss: {loss.item():.4f} | Acc: {100.*correct/total:.2f}%")
    epoch_acc = 100. * correct / total
    print(f"Epoch {epoch+1} | Avg Loss: {total_loss/len(loader):.4f} | Acc: {epoch_acc:.2f}%")
    if epoch_acc > best_acc:
        best_acc = epoch_acc
        torch.save(clf_model.state_dict(), "checkpoints/classifier_ssl_single_domain.pth")
        print(f"--> Saved best accuracy {best_acc:.2f}%")
