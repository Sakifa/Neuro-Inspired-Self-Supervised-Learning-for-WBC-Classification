import matplotlib.pyplot as plt
import numpy as np
import os
import re

def parse_ssl_loss(log_path):
    epochs, losses = [], []
    if not os.path.exists(log_path):
        return epochs, losses
    with open(log_path, 'r') as f:
        for line in f:
            if "Average Loss" in line:
                match = re.search(r"Epoch (\d+).*Average Loss: ([\d.]+)", line)
                if match:
                    epochs.append(int(match.group(1)))
                    losses.append(float(match.group(2)))
    return epochs, losses

def generate_loss_plots(v7_log, v8_log):
    plt.figure(figsize=(10, 6))
    
    e7, l7 = parse_ssl_loss(v7_log)
    if e7: plt.plot(e7, l7, label='Single-Domain SSL (Raabin)', marker='o', linewidth=2)
    
    e8, l8 = parse_ssl_loss(v8_log)
    if e8: plt.plot(e8, l8, label='Multi-Domain SSL (Raabin + MultiFocus)', marker='s', linewidth=2)
    
    plt.title('SSL Pre-training Convergence (Contrastive Loss)', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('NT-Xent Loss', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('plots/ssl_loss_convergence.png', dpi=300)
    print("Generated: plots/ssl_loss_convergence.png")

def generate_comparison_bar():
    # Performance on PBC (OOD) - Based on V7 results (the definitive win)
    labels = ['Overall Accuracy', 'Macro F1-Score']
    ssl_scores = [48.0, 39.0] # 0.39 * 100
    scratch_scores = [38.0, 25.0] # 0.25 * 100
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 6))
    rects1 = ax.bar(x - width/2, ssl_scores, width, label='SSL Learning', color='#2ecc71')
    rects2 = ax.bar(x + width/2, scratch_scores, width, label='Baseline Scratch', color='#e74c3c')
    
    ax.set_ylabel('Score (%)')
    ax.set_title('Out-of-Distribution Performance (PBC Dataset)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('plots/ood_comparison.png', dpi=300)
    print("Generated: plots/ood_comparison.png")

def generate_subtype_win_plot():
    # Subtype-wise wins on PBC (OOD)
    subtypes = ['Basophil', 'Lymphocyte', 'Neutrophil', 'Eosinophil']
    ssl_f1 = [0.27, 0.91, 0.62, 0.15]
    scratch_f1 = [0.01, 0.57, 0.52, 0.01]
    
    x = np.arange(len(subtypes))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, ssl_f1, width, label='SSL Learning', color='#3498db')
    ax.bar(x + width/2, scratch_f1, width, label='Baseline Scratch', color='#95a5a6')
    
    ax.set_ylabel('F1-Score')
    ax.set_title('Domain Generalization per Subtype (PBC Dataset)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(subtypes)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('plots/subtype_generalization_wins.png', dpi=300)
    print("Generated: plots/subtype_generalization_wins.png")

if __name__ == "__main__":
    os.makedirs('plots', exist_ok=True)
    # Default to the most recent successful logs if available
    v7_log = '../logs/wbc_v7_889415.log'
    v8_log = '../logs/wbc_v8_889417.log'
    
    generate_loss_plots(v7_log, v8_log)
    generate_comparison_bar()
    generate_subtype_win_plot()
