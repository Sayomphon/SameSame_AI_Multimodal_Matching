#!/usr/bin/env python3
"""Download the Shopee Product Matching dataset into data/shopee/.

Requires Kaggle credentials (https://www.kaggle.com/settings -> API):
either ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY env vars
(see .env.example). Credentials are never printed or stored by this script.

The dataset is distributed under Kaggle competition rules — review them
before redistributing any part of it or using it commercially.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "shopee-product-matching"
EXPECTED_FILES = ("train.csv", "train_images")


def have_credentials() -> bool:
    if (Path.home() / ".kaggle" / "kaggle.json").exists():
        return True
    return bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/shopee"))
    parser.add_argument("--keep-zip", action="store_true", help="keep the downloaded archive")
    args = parser.parse_args()

    if not have_credentials():
        print(
            "Kaggle credentials not found.\n"
            "  1) Create an API token at https://www.kaggle.com/settings\n"
            "  2) Save it to ~/.kaggle/kaggle.json (chmod 600)\n"
            "     or export KAGGLE_USERNAME / KAGGLE_KEY (see .env.example)\n"
            "  3) Accept the competition rules on the Kaggle page first:\n"
            f"     https://www.kaggle.com/c/{COMPETITION}",
            file=sys.stderr,
        )
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / f"{COMPETITION}.zip"

    if not archive.exists():
        print(f"Downloading {COMPETITION} -> {archive} ...")
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [sys.executable, "-m", "kaggle", "competitions", "download",
             "-c", COMPETITION, "-p", str(args.out)],
            check=False,
        )
        if result.returncode != 0:
            print("kaggle CLI failed — is the package installed (pip install kaggle) "
                  "and are the competition rules accepted?", file=sys.stderr)
            return result.returncode

    print("Extracting ...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(args.out)  # noqa: S202 - trusted Kaggle archive, fixed dest

    missing = [name for name in EXPECTED_FILES if not (args.out / name).exists()]
    if missing:
        print(f"Extraction incomplete, missing: {missing}", file=sys.stderr)
        return 1

    if not args.keep_zip:
        archive.unlink()

    n_images = sum(1 for _ in (args.out / "train_images").iterdir())
    print(f"Done: {args.out / 'train.csv'} + {n_images} images")
    print("Reminder: dataset usage is governed by the Kaggle competition rules.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
