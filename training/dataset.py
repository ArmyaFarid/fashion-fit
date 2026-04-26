import os
import random

import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split


def pad_to_square():
    def _pad(img):
        w, h   = img.size
        size   = max(w, h)
        corner = img.getpixel((0, 0))
        out    = Image.new("RGB", (size, size), corner)
        out.paste(img, ((size - w) // 2, (size - h) // 2))
        return out
    return transforms.Lambda(_pad)


def seed_worker(worker_id):
    import numpy as np
    worker_seed = torch.initial_seed() % 2**32
    import random as _r
    _r.seed(worker_seed)
    import numpy as _np
    _np.random.seed(worker_seed)


class VITONDataset(Dataset):

    def __init__(self, cfg, mode="train"):
        self.cfg = cfg

        if mode == "train":
            self.person_dir     = os.path.join(cfg.data_root, cfg.person_dir)
            self.cloth_dir      = os.path.join(cfg.data_root, cfg.cloth_dir)
            self.agnostic_dir   = os.path.join(cfg.data_root, cfg.agnostic_dir)
            self.dense_pose_dir = os.path.join(cfg.data_root, cfg.dense_pose_dir)
        else:
            raise ValueError("VITONDataset est réservé au mode='train' pour train/val.")

        self.files = sorted(os.listdir(self.person_dir))

        self.transform = transforms.Compose([
            pad_to_square(),
            transforms.Resize((cfg.img_h, cfg.img_w)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]

        person                  = self.transform(Image.open(os.path.join(self.person_dir,     fname)).convert("RGB"))
        cloth                   = self.transform(Image.open(os.path.join(self.cloth_dir,      fname)).convert("RGB"))
        person_cloth_placeholder = self.transform(Image.open(os.path.join(self.agnostic_dir,  fname)).convert("RGB"))
        dense_pose              = self.transform(Image.open(os.path.join(self.dense_pose_dir, fname)).convert("RGB"))

        return person, cloth, person_cloth_placeholder, dense_pose


class RandomClothPairingDataset(Dataset):

    def __init__(self, cfg, mode="test", indices=None, random_seed=42):
        self.cfg = cfg

        if mode != "test":
            raise ValueError("RandomClothPairingDataset est réservé au mode='test'.")

        self.person_dir     = os.path.join(cfg.data_root, cfg.test_person_dir)
        self.cloth_dir      = os.path.join(cfg.data_root, cfg.test_cloth_dir)
        self.agnostic_dir   = os.path.join(cfg.data_root, cfg.test_agnostic_dir)
        self.dense_pose_dir = os.path.join(cfg.data_root, cfg.test_dense_pose_dir)

        self.files   = sorted(os.listdir(self.person_dir))
        self.indices = list(range(len(self.files))) if indices is None else list(indices)

        self.transform = transforms.Compose([
            pad_to_square(),
            transforms.Resize((cfg.img_h, cfg.img_w)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])

        rng = random.Random(random_seed)
        self.random_cloth_index_map = {}

        for idx in self.indices:
            candidates = [j for j in self.indices if j != idx]
            chosen = rng.choice(candidates) if candidates else idx
            self.random_cloth_index_map[idx] = chosen

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, local_idx):
        idx   = self.indices[local_idx]
        fname = self.files[idx]

        person                   = self.transform(Image.open(os.path.join(self.person_dir,     fname)).convert("RGB"))
        person_cloth_placeholder = self.transform(Image.open(os.path.join(self.agnostic_dir,   fname)).convert("RGB"))
        dense_pose               = self.transform(Image.open(os.path.join(self.dense_pose_dir, fname)).convert("RGB"))

        cloth_fname = self.files[self.random_cloth_index_map[idx]]
        cloth       = self.transform(Image.open(os.path.join(self.cloth_dir, cloth_fname)).convert("RGB"))

        return person, cloth, person_cloth_placeholder, dense_pose, fname, cloth_fname


def create_all_dataloaders(cfg):
    split_generator = torch.Generator().manual_seed(cfg.seed)

    full_train_dataset = VITONDataset(cfg, mode="train")
    train_size = int(cfg.train_split * len(full_train_dataset))
    val_size   = len(full_train_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=split_generator,
    )

    train_loader_generator = torch.Generator().manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=train_loader_generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    test_root_files = sorted(os.listdir(os.path.join(cfg.data_root, cfg.test_person_dir)))
    num_test_total  = len(test_root_files)

    perm_generator = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(num_test_total, generator=perm_generator).tolist()

    num_test          = int(cfg.test_split * num_test_total)
    test_indices      = perm[:num_test]
    production_indices = perm[num_test:]

    test_dataset       = RandomClothPairingDataset(cfg, mode="test", indices=test_indices,       random_seed=cfg.seed + 100)
    production_dataset = RandomClothPairingDataset(cfg, mode="test", indices=production_indices, random_seed=cfg.seed + 200)

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    production_loader = DataLoader(
        production_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    return train_loader, val_loader, test_loader, production_loader
