"""Restore the exact original simulator to an ignored local directory."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "d5e993c91b16e211b4cac53de37f9e2797a69417c3611e3967b8bf948d094cd3"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    with args.archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Unexpected archive SHA-256; use the original supplied ZIP")
    private = ROOT / "private"
    private.mkdir(exist_ok=True)
    dest = private / "ART_Simulator"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    with tempfile.TemporaryDirectory(dir=private) as temp:
        tmp = Path(temp)
        with zipfile.ZipFile(args.archive) as z:
            for entry in z.infolist():
                p = PurePosixPath(entry.filename)
                if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != "ART_Simulator" or "\\" in entry.filename:
                    raise ValueError(f"Unsafe path: {entry.filename}")
                if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Symlink in archive")
                z.extract(entry, tmp)
        shutil.move(str(tmp / "ART_Simulator"), str(dest))
    print(f"Restored private runtime: {dest}")
    print("Do not publish this directory or its patient-linked inputs.")

if __name__ == "__main__":
    main()
