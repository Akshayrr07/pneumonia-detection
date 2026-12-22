"""Rebuild public/samples/ from original test-split images.

Selection rule, fixed before any prediction was run on these files: for each true
class, the two rows of data/splits/test.csv with the smallest SHA-256, from
different patients. Metadata segments are removed without re-encoding.

Usage (macOS, for `sips`): python3 scripts/make-samples.py <dir holding chest_xray/>
"""
import csv, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend/public/samples"
NAMES = {"0": ("normal", "Normal"), "1": ("bacterial", "Bacterial Pneumonia"), "2": ("viral", "Viral Pneumonia")}


def strip(data: bytes) -> bytes:
    """Drop APP1-APP13, APP15 and comment segments from a JPEG."""
    out, at = bytearray(data[:2]), 2
    while data[at + 1] != 0xDA:
        end = at + 2 + int.from_bytes(data[at + 2 : at + 4], "big")
        if not (0xE1 <= data[at + 1] <= 0xED or data[at + 1] in (0xEF, 0xFE)):
            out += data[at:end]
        at = end
    return bytes(out + data[at:])


rows = sorted(csv.DictReader((ROOT / "data/splits/test.csv").open()), key=lambda r: r["sha256"])
samples = []
for code, (slug, label) in NAMES.items():
    patients: list[str] = []
    for row in rows:
        if row["encoded_label"] != code or row["patient_id"] in patients:
            continue
        patients.append(row["patient_id"])
        source = row["original_path"].removeprefix("dataset_1/")
        data = (Path(sys.argv[1]) / "chest_xray" / source).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"], source
        name = f"{slug}-{len(patients)}"
        (OUT / f"{name}.jpeg").write_bytes(strip(data))
        thumb = OUT / f"{name}.thumb.jpeg"
        subprocess.run(["sips", "-Z", "240", "-s", "formatOptions", "70", str(OUT / f"{name}.jpeg"), "--out", str(thumb)], check=True, capture_output=True)
        thumb.write_bytes(strip(thumb.read_bytes()))
        samples.append({"id": name, "label": label, "source": source, "sourceSha256": row["sha256"]})
        if len(patients) == 2:
            break

(OUT / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
