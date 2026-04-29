import os
import csv
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
import torchvision.transforms as T
from collections import Counter


LABEL_MAP = {
    'basophil': 0, 'eosinophil': 1, 'lymphocyte': 2,
    'monocyte': 3, 'neutrophil': 4
}


class WBCDataset(Dataset):
  
    def __init__(self, root_dirs, mode='ssl', split='all', seed=42):
        self.mode = mode
        self.split = split
        self.image_paths = []
        self.labels = []

        for root in root_dirs:
            walk_list = sorted(list(os.walk(root)))
            for subdir, _, files in walk_list:
                class_name = os.path.basename(subdir).lower()
                for key in LABEL_MAP:
                    if key in class_name:
                        valid_files = [f for f in files if (not f.startswith('.')) and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                        valid_files.sort()

                        if len(valid_files) == 0:
                            continue

                        rng = random.Random(42)
                        rng.shuffle(valid_files)

                        split_point = int(0.8 * len(valid_files))

                        if self.split == 'train':
                            selected_files = valid_files[:split_point]
                        elif self.split == 'test':
                            selected_files = valid_files[split_point:]
                        else:
                            selected_files = valid_files

                        for f in selected_files:
                            self.image_paths.append(os.path.join(subdir, f))
                            self.labels.append(LABEL_MAP[key])

        if self.mode == 'ssl':
            self.ssl_transform = T.Compose([
                T.RandomResizedCrop(224, scale=(0.3, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(360),
                T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
                T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
                T.ToTensor(),
                T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        else:
            self.transform = T.Compose([
                T.Resize((224, 224)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.ToTensor(),
                T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])

    def __len__(self): return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        if self.mode == 'ssl':
            return self.ssl_transform(img), self.ssl_transform(img)
        else:
            return self.transform(img), self.labels[idx]


class MultiFocusLabeledDataset(Dataset):
    
    MF_LABEL_MAP = {
        'seg_neutrophil': 4, 'band_neutrophil': 4,
        'lymphocyte': 2, 'eosinophil': 1,
        'monocyte': 3, 'basophil': 0
    }

    def __init__(self, data_dir, labels_csv, split='all'):
        self.image_paths = []
        self.labels = []
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        stack_labels = []
        with open(labels_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = row['label'].strip()
                if label in self.MF_LABEL_MAP:
                    stack_labels.append((int(row['img_num']), self.MF_LABEL_MAP[label]))

        stack_labels.sort(key=lambda x: x[0])
        rng = random.Random(42)
        rng.shuffle(stack_labels)

        split_point = int(0.8 * len(stack_labels))
        if split == 'train':
            selected = stack_labels[:split_point]
        elif split == 'test':
            selected = stack_labels[split_point:]
        else:
            selected = stack_labels

        for stack_id, label in selected:
            img_path = os.path.join(data_dir, f"{stack_id}_5.jpg")
            if os.path.exists(img_path):
                self.image_paths.append(img_path)
                self.labels.append(label)

        print(f"[MultiFocus Supervised] Loaded {len(self.image_paths)} images (plane 5) | split={split}")

    def __len__(self): return len(self.image_paths)
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


def get_balanced_sampler(dataset):
    """Return a WeightedRandomSampler that oversamples minority classes."""
    label_counts = Counter(dataset.labels)
    total_samples = len(dataset.labels)
    class_weights = {cls: total_samples / count for cls, count in label_counts.items()}
    sample_weights = [class_weights[label] for label in dataset.labels]
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
