"""Recompute the pilot from paired predictions and verify the companion ZIP by SHA-256."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile


def pilot():
    path = Path(__file__).resolve().parent / "evidence/pilot_38.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    both = flipped = aligned = conflict = 0
    for row in rows:
        predictions = [int(row["color_0"]), int(row["color_1"])]
        label = int(row["target_class"])
        both += all(value == label for value in predictions)
        flipped += predictions[0] != predictions[1]
        aligned += predictions[label] == label
        conflict += predictions[1-label] == label
    n = len(rows)
    print(f"n={n}  Q={100*both/n:.2f}%  F={100*flipped/n:.2f}%  G={100*(aligned-conflict)/n:.2f} pp")


def verify_archive(path):
    with ZipFile(path) as archive:
        entries = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode())))
        expected = {r["path"] for r in entries} | {"manifest.csv", "README.txt"}
        if expected != set(archive.namelist()) or len(archive.namelist()) != len(entries)+2:
            raise ValueError("Missing, duplicate or unexpected members")
        for row in entries:
            digest = hashlib.sha256()
            with archive.open(row["path"]) as source:
                for block in iter(lambda: source.read(1024*1024), b""):
                    digest.update(block)
            if digest.hexdigest() != row["sha256"] or archive.getinfo(row["path"]).file_size != int(row["bytes"]):
                raise ValueError(row["path"])
    print(f"Verified {len(entries)} members")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    pilot()
    if args.archive:
        verify_archive(args.archive)
