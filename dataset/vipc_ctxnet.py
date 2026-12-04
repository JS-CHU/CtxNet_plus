import pickle
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


DEFAULT_ROOT = Path("vipc/ShapeNetViPC_2")
NUM_POINTS = 2048
DCG_BATCH_SIZE = 16
SEEN = {
    "02691156": "Airplane",
    "02933112": "Cabinet",
    "02958343": "Car",
    "03001627": "Chair",
    "03636649": "Lamp",
    "04256520": "Sofa",
    "04379243": "Table",
    "04530566": "Watercraft",
}
UNSEEN = {
    "02828884": "Bench",
    "03211117": "Display",
    "03691459": "Speaker",
    "04401088": "Telephone",
}
CATEGORIES = {**SEEN, **UNSEEN, "04090263": "Rifle"}


class ViPCViews(Dataset):
    def __init__(self, root, split):
        if split not in ("train", "test"):
            raise ValueError(f"unknown ViPC split {split}")
        self.root = Path(root)
        self.partial_root = self.root / "ShapeNetViPC-Partial"
        self.target_root = self.root / "ShapeNetViPC-GT"
        classes = SEEN if split == "train" else CATEGORIES
        groups = {code: [] for code in classes}
        self.missing = []
        rows = (self.root / f"{split}_list.txt").read_text().splitlines()
        for row in rows:
            record = row.strip()
            category = record.split("/", 1)[0]
            if category not in groups:
                continue
            filename = f"{record}_{NUM_POINTS}.dat"
            if (self.partial_root / filename).is_file() and (self.target_root / filename).is_file():
                groups[category].append(record)
            else:
                self.missing.append(record)
        for category, records in groups.items():
            if not records:
                raise RuntimeError(f"no paired {split} views for {classes[category]}")
        self.records = [record for records in groups.values() for record in records]
        if len(self.records) != len(set(self.records)):
            raise ValueError(f"duplicate ViPC {split} views")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        filename = f"{self.records[index]}_{NUM_POINTS}.dat"
        with (self.partial_root / filename).open("rb") as stream:
            partial = pickle.load(stream).astype(np.float32)
        with (self.target_root / filename).open("rb") as stream:
            target = pickle.load(stream).astype(np.float32)
        if partial.shape != (NUM_POINTS, 3) or target.shape != (NUM_POINTS, 3):
            raise ValueError(f"expected {NUM_POINTS} points in {filename}")
        center = target.mean(axis=0)
        centered = target - center
        radius = np.max(np.sqrt(np.sum(abs(centered ** 2), axis=-1)))
        if not np.isfinite(radius) or radius == 0:
            raise ValueError(f"invalid ground-truth radius in {filename}")
        return (partial - center) / radius, centered / radius
