#!/bin/bash
#SBATCH --job-name=wbc_single
#SBATCH --output=logs/single_domain_%j.log
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00

source ~/.bashrc
conda activate rajgpu
cd /mmfs1/home/2262aktars/WBC_Hebbian_SSL/WBC_Subtype_SSL
export PYTHONPATH=/mmfs1/home/2262aktars/WBC_Hebbian_SSL/WBC_Subtype_SSL:$PYTHONPATH

echo "=== Phase 1: SSL pre-training (Raabin only) ==="
python experiments/single_domain/train_ssl.py

echo "=== Experiment 1: Fine-tuning SSL backbone ==="
python experiments/single_domain/train_classifier_ssl.py

echo "=== Experiment 2: Training from scratch ==="
python experiments/single_domain/train_classifier_scratch.py

echo "=== Evaluation ==="
python experiments/single_domain/evaluate.py

echo "Single-domain experiment complete!"
