import shutil
from pathlib import Path

import torch
import pandas as pd

from src.training.utils import hash_file


def compute_class_weights(csv_path, device):
    df = pd.read_csv(csv_path)

    counts = df["encoded_label"].value_counts().sort_index()
    total = len(df)
    num_classes = len(counts)

    weights = total / (num_classes * counts)
    weights = torch.tensor(weights.values, dtype=torch.float).to(device)

    return weights


def layout_images_by_sha256(registry_csv, search_roots, raw_root):
    """Copy images found anywhere under ``search_roots`` to their registry paths.

    Files are matched by content hash only, so their names and folders do not
    matter. Returns what matched and which registry paths are still missing.
    """
    registry = pd.read_csv(registry_csv)
    wanted = dict(zip(registry["sha256"], registry["original_path"]))
    found = {}
    duplicates = 0
    for root in search_roots:
        for path in sorted(Path(root).rglob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not path.is_file():
                continue
            digest = hash_file(path)
            if digest in found:
                duplicates += 1
            elif digest in wanted:
                found[digest] = path

    for digest, source in found.items():
        target = Path(raw_root) / wanted[digest]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    return {
        "matched": len(found),
        "total": len(wanted),
        "duplicates": duplicates,
        "missing": sorted(path for digest, path in wanted.items() if digest not in found),
    }
