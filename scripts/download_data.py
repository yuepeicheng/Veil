"""Download the IMDB Spoiler Dataset from Kaggle into data/raw/.

Why a script instead of clicking "Download" on Kaggle?
Because in week 8 a GitHub Actions runner will need to fetch this data with no
human around. Anything a human does by hand once, you will do by hand fifty
times. Scripts are how you stop doing that.

Usage:
    python scripts/download_data.py

Prerequisite — a Kaggle API token:
    1. Log in to kaggle.com, click your avatar -> Settings.
    2. Under "API", click "Create New Token". A kaggle.json file downloads.
    3. Move it into place and lock down the permissions:
           mkdir -p ~/.kaggle
           mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
           chmod 600 ~/.kaggle/kaggle.json

    (chmod 600 = only your user can read/write it. The Kaggle CLI warns if the
    file is world-readable, because it holds a credential.)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# Kaggle's identifier for the dataset: <owner>/<dataset-slug>
DATASET = "rmisra/imdb-spoiler-dataset"

# Paths are built relative to this file, never relative to the shell's cwd.
# __file__ is scripts/download_data.py, so parents[1] is the project root.
# This means the script works no matter which directory you run it from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# The two files we expect to end up with.
EXPECTED_FILES = ["IMDB_reviews.json", "IMDB_movie_details.json"]


def check_credentials() -> None:
    """Fail early with a useful message instead of a confusing 401 later."""
    token_path = Path.home() / ".kaggle" / "kaggle.json"
    env_creds = os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")

    if not token_path.exists() and not env_creds:
        sys.exit(
            "No Kaggle credentials found.\n"
            f"  Expected a token at {token_path}, or KAGGLE_USERNAME +\n"
            "  KAGGLE_KEY set as environment variables.\n"
            "  See the setup steps in the docstring at the top of this file."
        )


def already_downloaded() -> bool:
    return all((RAW_DIR / name).exists() for name in EXPECTED_FILES)


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # We shell out to the `kaggle` CLI rather than importing the Python client,
    # because the CLI's interface is stable across versions while the Python
    # API has moved around. Fewer moving parts to break.
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin is None:
        sys.exit(
            "The `kaggle` command was not found.\n"
            "  Activate the virtualenv first:  source .venv/bin/activate"
        )

    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        DATASET,
        "-p",
        str(RAW_DIR),
        "--unzip",  # extract the archive and remove the .zip afterwards
    ]

    print(f"Downloading {DATASET} -> {RAW_DIR}")
    print("This is roughly 350 MB. Grab a coffee.\n")

    # check=True makes a non-zero exit code raise instead of being ignored.
    # Silent failure is the worst kind of failure.
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        sys.exit(f"\nkaggle exited with code {result.returncode}. Nothing downloaded.")


def report() -> None:
    print("\nFiles in data/raw:")
    for path in sorted(RAW_DIR.iterdir()):
        if path.name == ".gitkeep":
            continue
        size_mb = path.stat().st_size / 1_000_000
        print(f"  {path.name:<28} {size_mb:>8.1f} MB")

    missing = [name for name in EXPECTED_FILES if not (RAW_DIR / name).exists()]
    if missing:
        print(f"\nWarning: expected but did not find: {', '.join(missing)}")
        print("The dataset layout may have changed. Check the Kaggle page.")
    else:
        print("\nDone. Both expected files are present.")


def main() -> None:
    if already_downloaded():
        print("Data already present in data/raw — nothing to do.")
        report()
        return

    check_credentials()
    download()
    report()


# This guard means the file can be imported (e.g. by a test) without the
# download firing off as a side effect. Only a direct `python thisfile.py` runs main().
if __name__ == "__main__":
    main()
