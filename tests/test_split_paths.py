import csv
from pathlib import Path, PurePosixPath, PureWindowsPath

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"


def test_committed_split_paths_are_relative_with_forward_slashes():
    for split in ("train", "val", "test"):
        with (SPLITS / f"{split}.csv").open(newline="") as handle:
            paths = [row["original_path"] for row in csv.DictReader(handle)]
        assert paths
        for path in paths:
            assert "\\" not in path, path
            assert not PureWindowsPath(path).drive, path
            assert not PurePosixPath(path).is_absolute(), path
