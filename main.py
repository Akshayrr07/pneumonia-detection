import argparse
import json
import multiprocessing
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image

from src.data.dataloader import get_dataloaders
from src.data.dataset import DEFAULT_RAW_ROOT, PneumoniaDataset
from src.data.transforms import get_inference_transform, get_val_transforms
from src.data.utils import compute_class_weights
from src.inference.checkpoint import (
    BINARY_CLASS_INDEX_LABELS,
    BINARY_TASK,
    SUBTYPE_CLASS_INDEX_LABELS,
    SUBTYPE_TASK,
    THREE_CLASS_CLASS_INDEX_LABELS,
    THREE_CLASS_TASK,
    CheckpointMetadata,
    load_trusted_checkpoint,
)
from src.models.model_factory import get_model
from src.training.trainer import Trainer
from src.training.utils import hash_file, seed_everything

TASKS = (BINARY_TASK, SUBTYPE_TASK)
# Cloudflare Pages rejects larger files, and the app is to run these in the browser.
MAX_ONNX_BYTES = 25 * 1024 * 1024


def train_model(model_name, train_loader, val_loader, device, run_metadata=None):
    print(f"\n🚀 Training {model_name.upper()}...\n")

    os.makedirs("saved_models", exist_ok=True)

    model = get_model(model_name, num_classes=3, freeze=False).to(device)

    # 🔥 Class weights (important)
    class_weights = torch.tensor([1.0, 1.0, 1.6]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 🔥 Correct LR
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # 🔥 Scheduler (major boost)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=2,
        factor=0.3,
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        run_metadata=run_metadata,
    )

    save_path = f"saved_models/{model_name}.pt"

    trainer.train(
        epochs=30,
        patience=7,
        save_path=save_path
    )

    print(f"✅ {model_name} best model saved at {save_path}\n")

    # 🔥 GPU cleanup (critical for multi-model training)
    del model
    torch.cuda.empty_cache()


def main():
    seed = 42
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_to_train = ["mobilenet", "efficientnet", "resnet", "densenet"]

    print(f"🔥 Using device: {device}\n")

    # 🔹 Load data once
    train_loader, val_loader, test_loader, run_metadata = get_dataloaders(
        "data/splits/train.csv",
        "data/splits/val.csv",
        "data/splits/test.csv",
        seed=seed,
        config={
            "model_names": models_to_train,
            "optimizer": "Adam",
            "training": {
                "learning_rate": 0.0001,
                "epochs": 30,
                "patience": 7,
                "min_delta": 0.002,
                "selection_metric": "val_loss",
            },
        },
        return_metadata=True,
    )

    for model_index, model_name in enumerate(models_to_train):
        # Re-seed before constructing each model so the loop order is not part
        # of the random initialization stream.
        model_seed = seed_everything(seed + model_index)
        model_metadata = {
            **run_metadata,
            **CheckpointMetadata.from_task(THREE_CLASS_TASK).to_dict(),
            "seed": model_seed,
            "model_name": model_name,
        }
        train_model(model_name, train_loader, val_loader, device, model_metadata)

    print("\n🎯 ALL MODELS TRAINED SUCCESSFULLY\n")


# =========================
# TWO-STAGE (SERVING) MODELS
# =========================

def task_frame(frame, task):
    """Turn three-class split rows into the rows and labels of one serving task."""
    labels = THREE_CLASS_CLASS_INDEX_LABELS
    if task == BINARY_TASK:
        normal = frame["encoded_label"].map(labels) == BINARY_CLASS_INDEX_LABELS[0]
        return frame.assign(encoded_label=(~normal).astype(int))
    index_of = {label: index for index, label in SUBTYPE_CLASS_INDEX_LABELS.items()}
    mapped = frame["encoded_label"].map(labels).map(index_of)
    return frame[mapped.notna()].assign(encoded_label=mapped.dropna().astype(int))


def train_task(args, device):
    split_dir = Path(args.out_dir) / "splits" / args.task
    split_dir.mkdir(parents=True, exist_ok=True)
    derived, committed_hashes = [], {}
    for split in ("train", "val", "test"):
        source = Path(args.splits_dir) / f"{split}.csv"
        committed_hashes[split] = hash_file(source)
        derived.append(split_dir / f"{split}.csv")
        task_frame(pd.read_csv(source), args.task).to_csv(derived[-1], index=False)

    seed = seed_everything(42)
    # The test loader is built but never read here; selection is on validation only.
    train_loader, val_loader, _, run_metadata = get_dataloaders(
        *derived,
        batch_size=args.batch_size,
        seed=seed,
        num_workers=args.num_workers,
        split_hashes=committed_hashes,
        raw_root=args.raw_root,
        return_metadata=True,
        config={
            "model_names": [args.arch],
            "optimizer": "Adam",
            "training": {
                "learning_rate": args.lr,
                "epochs": args.epochs,
                "patience": args.patience,
                "min_delta": 0.002,
                "selection_metric": "val_loss",
            },
        },
    )

    contract = CheckpointMetadata.from_task(args.task)
    model = get_model(args.arch, contract.num_classes, pretrained=not args.no_pretrained).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        criterion=nn.CrossEntropyLoss(weight=compute_class_weights(derived[0], device)),
        optimizer=optimizer,
        scheduler=optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.3),
        run_metadata={
            **run_metadata,
            **contract.to_dict(),
            "seed": seed,
            "model_name": args.arch,
            "pretrained_imagenet": not args.no_pretrained or args.arch == "densenet",
        },
    ).train(epochs=args.epochs, patience=args.patience, save_path=Path(args.out_dir) / f"{args.task}.pt")


def _load_task_model(out_dir, task, device):
    path = Path(out_dir) / f"{task}.pt"
    state = load_trusted_checkpoint(path, expected_task=task)
    sidecar = json.loads(path.with_suffix(".pt.metadata.json").read_text(encoding="utf-8"))
    model = get_model(sidecar["model_name"], state.metadata.num_classes)
    model.load_state_dict(state)
    return model.to(device).eval(), sidecar["model_name"]


def binary_metrics(y_true, positive_probability):
    from sklearn.metrics import confusion_matrix, roc_auc_score

    y_true = np.asarray(y_true)
    y_pred = (np.asarray(positive_probability) >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    (tn, fp), (fn, tp) = matrix
    return {
        "accuracy": float((tp + tn) / matrix.sum()),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "auc": float(roc_auc_score(y_true, positive_probability)),
        "confusion_matrix": matrix.tolist(),
    }


def _end_to_end_metrics(y_true, pneumonia, viral):
    """Apply the serving hierarchy (0.5 threshold, then subtype) to three classes."""
    from sklearn.metrics import confusion_matrix, roc_auc_score

    predicted = np.where(pneumonia < 0.5, 0, np.where(viral > 0.5, 2, 1))
    probabilities = np.stack(
        [1 - pneumonia, pneumonia * (1 - viral), pneumonia * viral], axis=1
    )
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1, 2])
    per_class = {}
    for index, label in THREE_CLASS_CLASS_INDEX_LABELS.items():
        tp = matrix[index, index]
        fn = matrix[index].sum() - tp
        fp = matrix[:, index].sum() - tp
        tn = matrix.sum() - tp - fn - fp
        per_class[label] = {
            "sensitivity": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)),
        }
    return {
        "accuracy": float(np.trace(matrix) / matrix.sum()),
        "auc_macro_ovr": float(roc_auc_score(y_true, probabilities, multi_class="ovr")),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def evaluate_two_stage(args, device):
    """One pass over the test split gives both task reports and the combined one."""
    dataset = PneumoniaDataset(
        Path(args.splits_dir) / "test.csv",
        # Same steps as the inference transform, but picklable for loader workers.
        transform=get_val_transforms(),
        raw_root=args.raw_root,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers
    )
    models, names = {}, {}
    for task in TASKS:
        models[task], names[task] = _load_task_model(args.out_dir, task, device)

    labels, probabilities = [], {task: [] for task in TASKS}
    with torch.no_grad():
        for images, batch_labels in loader:
            labels.extend(batch_labels.tolist())
            for task, model in models.items():
                probabilities[task].append(torch.softmax(model(images.to(device)), 1).cpu().numpy())
    labels = np.array(labels)
    pneumonia = np.concatenate(probabilities[BINARY_TASK])[:, 1]
    viral = np.concatenate(probabilities[SUBTYPE_TASK])[:, 1]
    sick = labels != 0

    report = {
        "models": names,
        "test_rows": len(labels),
        "test_csv_sha256": hash_file(Path(args.splits_dir) / "test.csv"),
        "positive_class": {task: CheckpointMetadata.from_task(task).class_index_to_label[1] for task in TASKS},
        BINARY_TASK: binary_metrics(sick.astype(int), pneumonia),
        SUBTYPE_TASK: binary_metrics((labels[sick] == 2).astype(int), viral[sick]),
        "end_to_end": _end_to_end_metrics(labels, pneumonia, viral),
    }
    text = json.dumps(report, indent=2)
    (Path(args.out_dir) / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def export_onnx(args):
    """Export both models, check them on real test images, and save browser fixtures."""
    import onnxruntime as ort

    out_dir = Path(args.out_dir)
    fixture_dir = out_dir / "fixtures"
    (fixture_dir / "images").mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(Path(args.splits_dir) / "test.csv")
    sample = test.groupby("encoded_label").head(2)
    raw_root = Path(args.raw_root) if args.raw_root else DEFAULT_RAW_ROOT
    transform = get_inference_transform()
    records, tensors = [], []
    for number, row in enumerate(sample.itertuples()):
        source = raw_root / row.original_path
        copy = f"images/{number}_{source.name}"
        shutil.copyfile(source, fixture_dir / copy)
        with Image.open(source) as image:
            tensors.append(transform(image))
        records.append({"file": copy, "original_path": row.original_path, "label": int(row.encoded_label)})
    inputs = torch.stack(tensors)
    inputs.numpy().astype("<f4").tofile(fixture_dir / "inputs.f32")

    for task in TASKS:
        model, _ = _load_task_model(out_dir, task, torch.device("cpu"))
        path = out_dir / f"{task}.onnx"
        # The TorchScript exporter writes opset 17 directly, in a single file.
        torch.onnx.export(
            model,
            (inputs[:1],),
            str(path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            expected = model(inputs)
        for index, record in enumerate(records):
            got = session.run(None, {"input": inputs[index : index + 1].numpy()})[0][0]
            difference = float(np.abs(got - expected[index].numpy()).max())
            if not difference <= 1e-3:
                raise RuntimeError(f"{path.name} differs from PyTorch by {difference} on {record['file']}")
            record[f"{task}_probabilities"] = torch.softmax(expected[index], 0).tolist()
        size = path.stat().st_size
        print(f"{path.name}: {size / 1024 / 1024:.1f} MiB, matches PyTorch on {len(records)} test images")
        if size > MAX_ONNX_BYTES:
            print(f"WARNING: {path.name} is over 25 MiB and cannot be served from Cloudflare Pages")

    (fixture_dir / "fixtures.json").write_text(
        json.dumps(
            {
                "input_file": "inputs.f32",
                "input_shape": list(inputs.shape),
                "class_index_to_label": {
                    task: dict(CheckpointMetadata.from_task(task).class_index_to_label) for task in TASKS
                },
                "images": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    hashed = [out_dir / f"{task}.{ext}" for task in TASKS for ext in ("pt", "onnx")]
    hashed += [out_dir / "metrics.json"]
    hashed += sorted(path for path in fixture_dir.rglob("*") if path.is_file())
    (out_dir / "SHA256SUMS").write_text(
        "".join(f"{hash_file(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in hashed if p.is_file()),
        encoding="utf-8",
    )


def cli(argv=None):
    parser = argparse.ArgumentParser(
        description="Without --task, train the three-class research ensemble as before."
    )
    parser.add_argument("--task", choices=[*TASKS, "evaluate", "export"])
    parser.add_argument("--arch", default="mobilenet", choices=["mobilenet", "efficientnet", "resnet", "densenet"])
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--raw-root", help="default: data/raw_datasets")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-pretrained", action="store_true", help="for offline tests only")
    args = parser.parse_args(argv)

    if args.task is None:
        return main()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.task == "export":
        return export_onnx(args)
    if args.task == "evaluate":
        return evaluate_two_stage(args, device)
    return train_task(args, device)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    cli()