import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from core.model import Classifier
from core.dataset import WBCDataset, MultiFocusLabeledDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ['basophil', 'eosinophil', 'lymphocyte', 'monocyte', 'neutrophil']

exp1 = Classifier().to(device)
try:
    exp1.load_state_dict(torch.load("checkpoints/classifier_ssl_multi_domain.pth", map_location=device, weights_only=True))
    print("Loaded: SSL Fine-tuned (Multi-Domain)")
except FileNotFoundError:
    print("Warning: SSL model checkpoint not found.")

exp2 = Classifier().to(device)
try:
    exp2.load_state_dict(torch.load("checkpoints/classifier_scratch_multi_domain.pth", map_location=device, weights_only=True))
    print("Loaded: From Scratch (Multi-Domain)")
except FileNotFoundError:
    print("Warning: Scratch model checkpoint not found.")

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
mf_test = MultiFocusLabeledDataset(
    data_dir='./data/multifocus/multi-focus-wbc-dataset',
    labels_csv='./data/multifocus/multi-focus-wbc-dataset/labels.csv',
    split='test'
)
pbc_full = WBCDataset(root_dirs=['./data/pbc'], mode='clf', split='all')

rl = DataLoader(raabin_test, batch_size=64, shuffle=False)
ml = DataLoader(mf_test, batch_size=64, shuffle=False)
pl = DataLoader(pbc_full, batch_size=64, shuffle=False)

print(f"\nTest sets: Raabin 20%={len(raabin_test)}, Multi-Focus 20%={len(mf_test)}, PBC 100% (OOD)={len(pbc_full)}")

print("\n" + "="*60)
print("EXPERIMENT 1: Multi-Domain SSL -> Fine-tuned")
print("  SSL Pool: Raabin + Multi-Focus | Supervised: Raabin + Multi-Focus")
print("="*60)
evaluate(exp1, "Raabin 20% Test (in-domain)", rl)
evaluate(exp1, "Multi-Focus 20% Test (in-domain)", ml)
evaluate(exp1, "PBC 100% (Unseen OOD)", pl)

print("\n" + "="*60)
print("EXPERIMENT 2: Multi-Domain From Scratch")
print("  Supervised Pool: Raabin + Multi-Focus")
print("="*60)
evaluate(exp2, "Raabin 20% Test (in-domain)", rl)
evaluate(exp2, "Multi-Focus 20% Test (in-domain)", ml)
evaluate(exp2, "PBC 100% (Unseen OOD)", pl)
