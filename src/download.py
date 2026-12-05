"""Download the dataset from Google Drive and unzip it into data/raw/.

    python src/download.py <drive-folder-url>

The zip stores Thai filenames in cp874 without the UTF-8 flag, so a normal unzip
mangles them; we re-decode each name while extracting.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def unzip_thai(zip_path: Path, out: Path):
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if not info.flag_bits & 0x800:  # not UTF-8 flagged -> Python decoded it as cp437
                name = name.encode("cp437").decode("cp874", errors="replace")
            target = (out / name).resolve()
            if out.resolve() not in target.parents:  # refuse "../" paths
                raise ValueError(f"unsafe path in zip: {name}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))


def main():
    import gdown

    RAW.mkdir(parents=True, exist_ok=True)
    gdown.download_folder(sys.argv[1], output=str(RAW), quiet=False)
    for z in RAW.glob("*.zip"):
        print(f"unzipping {z.name}")
        unzip_thai(z, RAW)


if __name__ == "__main__":
    main()
