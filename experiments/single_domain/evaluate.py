import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from core.model import Classifier
from core.dataset import WBCDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ['basophil', 'eosinophil', 'lymphocyte', 'monocyte', 'neutrophil']

exp1 = Classifier().to(device)
exp1.load_state_dict(torch.load("checkpoints/classifier_ssl_single_domain.pth", map_location=device, weights_only=True))
print("Loaded: SSL Fine-tuned")

exp2 = Classifier().to(device)
exp2.load_state_dict(torch.load("checkpoints/classifier_scratch_single_domain.pth", map_location=device, weights_only=True))
print("Loaded: From Scratch")

def evaluate(model, name, loader):
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            preds_all.extend(model(imgs.to(device)).argmax(1).cpu().numpy())
            labels_all.extend(labels.numpy())
    print(f"\n--- {name} ---")
    print(classification_report(labels_all, preds_all, target_names=CLASS_NAMES, zero_division=0))

raabin_test = WBCDataset(root_dirs=['./data/raabin'], mode='clf', split='test')
pbc_full = WBCDataset(root_dirs=['./data/pbc'], mode='clf', split='all')

rl = DataLoader(raabin_test, batch_size=64, shuffle=False)
pl = DataLoader(pbc_full, batch_size=64, shuffle=False)

print(f"\nTest sets: Raabin 20%={len(raabin_test)}, PBC 100% (OOD)={len(pbc_full)}")

print("\n" + "="*60)
print("EXPERIMENT 1: SimCLR SSL -> Fine-tuned")
print("  SSL: Raabin (unsupervised) | Supervised: Raabin 80%")
print("="*60)
evaluate(exp1, "Raabin 20% Test (in-domain)", rl)
evaluate(exp1, "PBC 100% (Unseen OOD)", pl)

print("\n" + "="*60)
print("EXPERIMENT 2: From Scratch")
print("  Supervised: Raabin 80% only")
print("="*60)
evaluate(exp2, "Raabin 20% Test (in-domain)", rl)
evaluate(exp2, "PBC 100% (Unseen OOD)", pl)
