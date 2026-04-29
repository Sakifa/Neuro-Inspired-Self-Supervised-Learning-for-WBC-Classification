# WBC Subtype Classification via Self-Supervised Learning (SSL)

This repository provides a robust framework for White Blood Cell (WBC) classification using Self-Supervised Learning (SSL). The project validates how contrastive pre-training enables superior domain generalization compared to traditional supervised training, particularly for out-of-distribution (OOD) clinical datasets.

## 🔬 Scientific Highlights

*   **Representation Lead**: SSL achieves up to **+10% accuracy** and **+0.14 Macro F1** improvement on unseen laboratory datasets (PBC) compared to scratch-trained baselines.
*   **Minority Class Robustness**: Significant F1-score gains for rare cells (e.g., **+0.26 for Basophils**) in new domains where standard models typically fail.
*   **Invariant Features**: Learns features invariant to staining color, lighting, and microscope focus depth through strong data augmentation and Multi-Focus z-stack pairing.

## 🏗️ Technical Architecture

### Encoder Backbone
The model uses a **ResNet-4** backbone (4 residual blocks) designed for 224x224 RGB inputs:
- **Block 1-4**: Increasing filter density (64 -> 512).
- **Output**: 512-dimensional feature vector via Global Average Pooling.

### Training Phases
1.  **Phase 1 (SSL Pre-training)**: Trains the backbone using the **SimCLR (NT-Xent)** contrastive loss. It maximizes agreement between augmented views (color jitter, rotation, focus shifts) of the same cell.
2.  **Phase 2 (Fine-tuning)**: Attaches a linear classification head and trains end-to-end on labeled data.
3.  **Baseline (Scratch)**: Identical architecture trained from random initialization to isolate the SSL advantage.

## 📊 Evaluation Summary

| Model (SSL Type) | Dataset | Type | SSL Train Accuracy | SSL Test Accuracy | Scratch Train Accuracy | Scratch Test Accuracy | Gain |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SimCLR (Standard) | Raabin (20%) | In-domain | 99.05% | 97% | 98.01% | 95% | +2% |
| Unified Multi-Domain SSL | Raabin (20%) | In-domain | 99.32% | 98% | 98.59% | 96% | +2% |
| Unified Multi-Domain SSL | Multi-Focus (20%) | In-domain | 99.3% | 99% | 98.5% | 97% | +2% |
| Unified Multi-Domain SSL | PBC (100%) | OOD (Unseen) | - | 55% | - | 55% | 0% |
| Hybrid Hebbian + SimCLR | KRD-WBC (100%) | OOD (Unseen) | - | 53% | - | 52% | +1% |
| SimCLR (Standard) | PBC (100%) | OOD (Unseen) | - | 48% | - | 38% | +10% |

## 📂 Project Structure

- `core/`: Fundamental logic for the framework.
    - `dataset.py`: Unified loaders for Raabin/PBC folder structures.
    - `dataset_multifocus.py`: Focus-plane pairing logic for Multi-Focus data.
    - `model.py`: ResNet architecture and classifier definitions.
    - `loss.py`: NT-Xent contrastive loss implementation.
- `experiments/`: Targeted experimental pipelines.
    - `single_domain/`: Training on Raabin only (staining invariance focus).
    - `multi_domain/`: Unified training on Raabin + Multi-Focus (focus & staining invariance).
- `utils/`: Tools for plot generation and performance analysis.
- `checkpoints/`: Model weights saved during training.
- `logs/`: Slurm and python output logs.
- `plots/`: Performance visualizations (Loss curves, F1 comparisons).

## 🚀 Getting Started

### Installation
Ensure you have PyTorch, TorchVision, and Scikit-Learn installed.
```bash
pip install torch torchvision scikit-learn matplotlib pillow
```

### Running Experiments
Each experiment directory contains a `run.slurm` script for cluster execution or can be run manually:

**Single-Domain Pipeline:**
```bash
python experiments/single_domain/train_ssl.py
python experiments/single_domain/train_classifier_ssl.py
python experiments/single_domain/evaluate.py
```

**Multi-Domain Pipeline:**
```bash
python experiments/multi_domain/train_ssl.py
python experiments/multi_domain/train_classifier_ssl.py
python experiments/multi_domain/evaluate.py
```

## 📝 Citation
Developed for research on biologically-plausible and self-supervised feature extraction in hematology.
