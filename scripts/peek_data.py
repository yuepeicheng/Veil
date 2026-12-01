"""Print the schema of the raw data without loading 952 MB into memory.

The habit worth building: never call pd.read_json on a file you have not looked
at first. Look at two lines, learn the shape, then decide how to read the rest.

Usage:
    python scripts/peek_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def describe_value(value: object) -> str:
    """Render a value compactly: type, plus a preview if it is long text."""
    type_name = type(value).__name__
    if isinstance(value, str):
        if len(value) > 60:
            return f"{type_name}(len={len(value)})  {value[:60]!r}..."
        return f"{type_name}  {value!r}"
    if isinstance(value, list):
        return f"{type_name}(len={len(value)})  {str(value)[:60]}"
    return f"{type_name}  {value!r}"


def peek(filename: str, n_lines: int = 1) -> None:
    path = RAW_DIR / filename
    print("=" * 70)
    print(f"{filename}   ({path.stat().st_size / 1_000_000:.1f} MB)")
    print("=" * 70)

    # Opening a file and iterating it reads ONE LINE AT A TIME. Memory use stays
    # tiny no matter how big the file is. This is the whole trick for large data:
    # stream it, don't slurp it.
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            record = json.loads(line)
            print(f"\n--- record {i} : {len(record)} fields ---")
            for key, value in record.items():
                print(f"  {key:<18} {describe_value(value)}")
    print()


def main() -> None:
    peek("IMDB_reviews.json")
    peek("IMDB_movie_details.json")


if __name__ == "__main__":
    main()
