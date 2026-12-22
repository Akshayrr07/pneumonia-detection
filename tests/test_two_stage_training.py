import hashlib
import json

import pandas as pd
import pytest
from PIL import Image

import main
from src.data.utils import layout_images_by_sha256
from src.inference.checkpoint import load_trusted_checkpoint


def _write_image(path, shade):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (40, 32), color=shade).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_layout_matches_by_hash_and_reports_missing_and_duplicates(tmp_path):
    first = _write_image(tmp_path / "in" / "renamed.png", 10)
    _write_image(tmp_path / "in" / "copy" / "again.png", 10)
    registry = tmp_path / "registry.csv"
    pd.DataFrame(
        {"original_path": ["d/a.png", "d/b.png"], "sha256": [first, "0" * 64]}
    ).to_csv(registry, index=False)

    report = layout_images_by_sha256(registry, [tmp_path / "in"], tmp_path / "raw")

    assert (report["matched"], report["total"], report["duplicates"]) == (1, 2, 1)
    assert report["missing"] == ["d/b.png"]
    assert hashlib.sha256((tmp_path / "raw/d/a.png").read_bytes()).hexdigest() == first


def test_task_frames_follow_the_checkpoint_contract():
    frame = pd.DataFrame({"original_path": list("abc"), "encoded_label": [0, 1, 2]})

    assert main.task_frame(frame, "binary").encoded_label.tolist() == [0, 1, 1]
    subtype = main.task_frame(frame, "subtype")
    assert subtype.original_path.tolist() == ["b", "c"]
    assert subtype.encoded_label.tolist() == [0, 1]


def test_binary_metrics_on_known_predictions():
    metrics = main.binary_metrics([0, 0, 1, 1, 1], [0.1, 0.7, 0.9, 0.8, 0.2])

    assert metrics["confusion_matrix"] == [[1, 1], [1, 2]]
    assert metrics["accuracy"] == pytest.approx(0.6)
    assert metrics["sensitivity"] == pytest.approx(2 / 3)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert metrics["auc"] == pytest.approx(5 / 6)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("two_stage")
    rows = []
    for label in (0, 1, 2):
        for index in range(2):
            name = f"set/{label}_{index}.png"
            _write_image(root / "raw" / name, 40 + 80 * label + index)
            rows.append({"original_path": name, "encoded_label": label})
    for split in ("train", "val", "test"):
        (root / "splits").mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(root / "splits" / f"{split}.csv", index=False)

    common = [
        "--out-dir", str(root / "out"),
        "--splits-dir", str(root / "splits"),
        "--raw-root", str(root / "raw"),
    ]
    for task in ("binary", "subtype"):
        main.cli(["--task", task, "--epochs", "1", "--no-pretrained", *common])
    main.cli(["--task", "evaluate", "--num-workers", "2", *common])
    return root / "out", common


def test_both_tasks_train_load_and_report_test_metrics(trained):
    out, _ = trained

    for task in ("binary", "subtype"):
        load_trusted_checkpoint(out / f"{task}.pt", expected_task=task)
    metrics = json.loads((out / "metrics.json").read_text())
    for name in ("binary", "subtype"):
        assert {"accuracy", "sensitivity", "specificity", "auc", "confusion_matrix"} <= set(
            metrics[name]
        )
    assert len(metrics["end_to_end"]["confusion_matrix"]) == 3
    assert metrics["test_rows"] == 6


def test_export_writes_matching_onnx_and_browser_fixtures(trained):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    import numpy as np

    out, common = trained
    main.cli(["--task", "export", *common])

    fixtures = json.loads((out / "fixtures" / "fixtures.json").read_text())
    inputs = np.fromfile(out / "fixtures" / "inputs.f32", dtype="<f4").reshape(
        fixtures["input_shape"]
    )
    assert len(inputs) == len(fixtures["images"]) == 6
    session = ort.InferenceSession(str(out / "binary.onnx"), providers=["CPUExecutionProvider"])
    assert [session.get_inputs()[0].name, session.get_outputs()[0].name] == ["input", "logits"]
    logits = session.run(None, {"input": inputs[:1]})[0][0]
    probs = np.exp(logits) / np.exp(logits).sum()
    assert probs == pytest.approx(fixtures["images"][0]["binary_probabilities"], abs=1e-4)
    assert "binary.onnx" in (out / "SHA256SUMS").read_text()
