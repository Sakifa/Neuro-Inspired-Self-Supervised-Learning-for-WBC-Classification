import os
import csv
import random
from PIL import Image
from torch.utils.data import Dataset


TARGET_LABELS = {
    'seg_neutrophil', 'band_neutrophil',
    'lymphocyte', 'eosinophil', 'monocyte', 'basophil'
}


class MultiFocusSSLDataset(Dataset):
    """
    Loads multi-focus z-stacks and returns pairs of different focus planes
    for contrastive learning.
    """
    def __init__(self, data_dir, labels_csv, transform):
        self.data_dir = data_dir
        self.transform = transform
        self.stacks = {}

        valid_stacks = set()
        with open(labels_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['label'].strip() in TARGET_LABELS:
                    valid_stacks.add(int(row['img_num']))

        all_files = os.listdir(data_dir)
        for fname in all_files:
            if not fname.endswith('.jpg'):
                continue
            parts = fname.replace('.jpg', '').split('_')
            if len(parts) != 2:
                continue
            try:
                stack_id = int(parts[0])
                focus_plane = int(parts[1])
            except ValueError:
                continue

            if stack_id in valid_stacks:
                if stack_id not in self.stacks:
                    self.stacks[stack_id] = []
                self.stacks[stack_id].append(os.path.join(data_dir, fname))

        self.stack_ids = list(self.stacks.keys())
        total_images = sum(len(v) for v in self.stacks.values())
        print(f"[MultiFocus SSL] Loaded {len(self.stack_ids)} cell stacks ({total_images} images)")

    def __len__(self):
        return len(self.stack_ids)

    def __getitem__(self, idx):
        stack_id = self.stack_ids[idx]
        planes = self.stacks[stack_id]

        if len(planes) >= 2:
            p1, p2 = random.sample(planes, 2)
        else:
            p1 = p2 = planes[0]

        img1 = Image.open(p1).convert('RGB')
        img2 = Image.open(p2).convert('RGB')

        return self.transform(img1), self.transform(img2)
