"""Copy the required records from already extracted PhysioNet folders.

Existing matching files are reused; different files are never overwritten.
Example: python prepare_data.py --mitdb-source D:/Downloads/mitdb --nstdb-source D:/Downloads/nstdb
"""
from __future__ import annotations
import argparse
import hashlib
import shutil
from pathlib import Path

ECG_RECORDS = ["100", "103", "112", "113", "115", "117", "118", "119"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def copy_record(source, target, record, extensions):
    headers = [p for p in source.rglob(record + ".hea") if not ({"old", "x_mitdb"} & set(p.parts))]
    if not headers:
        raise FileNotFoundError(f"Cannot find {record}.hea under {source}. Extract the ZIP first.")
    if len(headers) > 1:
        raise ValueError(f"Multiple candidate headers for {record}; point to a more specific folder: {headers}")
    target.mkdir(parents=True, exist_ok=True)
    for ext in extensions:
        src = headers[0].with_suffix(ext)
        if not src.exists():
            if ext == ".atr":
                print(f"Optional annotation missing: {src}")
                continue
            raise FileNotFoundError(src)
        dst = target / src.name
        if dst.exists():
            if digest(src) != digest(dst):
                raise FileExistsError(f"Different file already exists: {dst}; resolve manually.")
        else:
            shutil.copy2(src, dst)
        print(dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mitdb-source", type=Path, required=True)
    p.add_argument("--nstdb-source", type=Path, required=True)
    p.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent / "data")
    p.add_argument("--profile", choices=["demo", "formal"], default="formal")
    args = p.parse_args()
    for rec in (ECG_RECORDS if args.profile == "formal" else ["118", "119"]):
        copy_record(args.mitdb_source, args.dest / "mitdb", rec, [".hea", ".dat", ".atr"])
    for rec in ["bw", "ma", "em"]:
        copy_record(args.nstdb_source, args.dest / "nstdb", rec, [".hea", ".dat"])


if __name__ == "__main__":
    main()
