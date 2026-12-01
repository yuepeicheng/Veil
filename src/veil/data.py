"""Loading the IMDB spoiler data.

The problem this module exists to solve
--------------------------------------
data/raw/IMDB_reviews.json is 952 MB of JSON Lines: 573,913 records, one JSON
object per line. The obvious thing to write is:

    df = pd.read_json("data/raw/IMDB_reviews.json", lines=True)

That works on a 24 GB machine. Measured on this one it takes 5.2s and 0.90 GB.
Not a disaster — but you will do it hundreds of times over nine weeks, and it
makes you reluctant to restart a kernel that needs restarting, which is how
notebooks end up in a corrupted, un-reproducible state.

So we pay the cost once and convert to Parquet. Parquet is a columnar binary
format: it stores each column separately and compresses it. Two consequences
that matter here, both measured on this machine:

  1. Reading is fast, because there is no text to parse.
     All 6 columns: 0.20s, versus 5.18s from JSON. About 26x.
  2. You can read *some* columns without touching the others. Asking for
     `is_spoiler` alone takes 0.02s, because it never pulls the review text off
     disk at all. That is 250x, and it is the difference between "I'll check the
     class balance" being a thought you act on and one you don't bother with.

The conversion streams the file line by line, so peak memory stays low
regardless of file size. That matters less at 1 GB and a lot at 100 GB, and the
pattern is identical, so it is worth learning now.

Which columns we keep, and why
------------------------------
The raw data has 7 fields. We keep 6 and drop `user_id` on purpose.

Rule: do not keep a feature you will not have at inference time. When the Chrome
extension scrapes a review off an IMDB page, it has the text. It does not have
that user's review history. A model that leans on user identity would score well
in testing and then fall over in production. That failure mode is common enough
to have a name: training/serving skew.

We keep `movie_id` even though it is not a feature, because in week 3 we need it
to split train/test *by movie*. If reviews of Fight Club appear in both train
and test, the model can memorise "Tyler Durden" as a spoiler word and post a
great score while having learned nothing transferable.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_REVIEWS = PROJECT_ROOT / "data" / "raw" / "IMDB_reviews.json"
RAW_MOVIES = PROJECT_ROOT / "data" / "raw" / "IMDB_movie_details.json"
PROCESSED_REVIEWS = PROJECT_ROOT / "data" / "processed" / "reviews.parquet"

# Fields pulled from each raw JSON record. Anything not listed is discarded.
KEEP_FIELDS = (
    "movie_id",
    "review_date",
    "is_spoiler",
    "review_text",
    "review_summary",
    "rating",
)

# How many records to accumulate before writing a batch to disk. Bigger batches
# mean better compression and fewer writes but more memory held at once. 50k is
# a comfortable middle.
CHUNK_SIZE = 50_000

# An explicit schema, declared up front rather than inferred.
#
# Why bother: ParquetWriter demands that every batch have an identical schema.
# If we let pandas guess per batch, a chunk where every `rating` happens to be
# missing would come out as a different type and the write would blow up 400,000
# rows in. Declaring the schema turns a rare, late, confusing failure into an
# early, obvious one.
SCHEMA = pa.schema(
    [
        ("movie_id", pa.string()),
        ("review_date", pa.timestamp("s")),
        ("is_spoiler", pa.bool_()),
        ("review_text", pa.string()),
        ("review_summary", pa.string()),
        ("rating", pa.float32()),
    ]
)


def stream_raw_reviews(path: Path = RAW_REVIEWS) -> Iterator[dict]:
    """Yield one trimmed record at a time from the raw JSON Lines file.

    This is a generator: the `yield` keyword means the function hands back one
    record and pauses, keeping its place, rather than building a list of all
    573,913 records and returning it. Memory stays flat.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            # .get() rather than [] so a record missing a field yields None
            # instead of crashing the whole conversion.
            yield {field: record.get(field) for field in KEEP_FIELDS}


def _chunk_to_table(records: list[dict]) -> pa.Table:
    """Turn a list of raw dicts into a typed Arrow table matching SCHEMA."""
    frame = pd.DataFrame.from_records(records, columns=list(KEEP_FIELDS))

    # 'rating' arrives as a string like '10'. Numbers should be stored as
    # numbers. errors="coerce" turns anything unparseable into NaN rather than
    # raising, which is what we want for a field that is sometimes absent.
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce").astype("float32")

    # 'review_date' arrives as '10 February 2006'. Giving to_datetime the exact
    # format is both much faster than letting it guess and safer: guessing can
    # silently swap day and month on ambiguous dates like '03 April'.
    frame["review_date"] = pd.to_datetime(
        frame["review_date"], format="%d %B %Y", errors="coerce"
    )

    frame["is_spoiler"] = frame["is_spoiler"].astype("bool")
    for column in ("movie_id", "review_text", "review_summary"):
        frame[column] = frame[column].fillna("").astype("str")

    return pa.Table.from_pandas(frame, schema=SCHEMA, preserve_index=False)


def build_reviews_parquet(force: bool = False) -> Path:
    """Convert the raw JSON Lines file to Parquet. Runs once; cheap thereafter."""
    if PROCESSED_REVIEWS.exists() and not force:
        print(f"{PROCESSED_REVIEWS.name} already exists — skipping conversion.")
        return PROCESSED_REVIEWS

    PROCESSED_REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    writer: pq.ParquetWriter | None = None
    buffer: list[dict] = []
    total = 0

    try:
        for record in stream_raw_reviews():
            buffer.append(record)

            if len(buffer) >= CHUNK_SIZE:
                table = _chunk_to_table(buffer)
                # The writer is created on the first batch, not before, so the
                # file is only touched once we know we have data to put in it.
                if writer is None:
                    writer = pq.ParquetWriter(
                        PROCESSED_REVIEWS, SCHEMA, compression="zstd"
                    )
                writer.write_table(table)
                total += len(buffer)
                buffer.clear()  # let Python reclaim the memory
                print(f"  {total:>7,} records written", end="\r")

        # Whatever is left over after the last full chunk.
        if buffer:
            table = _chunk_to_table(buffer)
            if writer is None:
                writer = pq.ParquetWriter(PROCESSED_REVIEWS, SCHEMA, compression="zstd")
            writer.write_table(table)
            total += len(buffer)
    finally:
        # `finally` guarantees this runs even if something above raised. Without
        # it, a crash mid-conversion leaves a half-written, unreadable Parquet
        # file with no footer.
        if writer is not None:
            writer.close()

    elapsed = time.perf_counter() - started
    raw_mb = RAW_REVIEWS.stat().st_size / 1_000_000
    out_mb = PROCESSED_REVIEWS.stat().st_size / 1_000_000
    print(
        f"\nWrote {total:,} records in {elapsed:.1f}s\n"
        f"  {raw_mb:,.0f} MB JSON -> {out_mb:,.0f} MB Parquet "
        f"({raw_mb / out_mb:.1f}x smaller)"
    )
    return PROCESSED_REVIEWS


def load_reviews(columns: list[str] | None = None) -> pd.DataFrame:
    """Load the reviews, building the Parquet file first if it is missing.

    Pass `columns` to read only what you need. Counting spoilers does not
    require loading 900 MB of review text:

        load_reviews(columns=["is_spoiler"])
    """
    if not PROCESSED_REVIEWS.exists():
        build_reviews_parquet()
    return pd.read_parquet(PROCESSED_REVIEWS, columns=columns)


def load_movies() -> pd.DataFrame:
    """Load movie metadata. Only 14 MB, so no conversion dance needed."""
    if not RAW_MOVIES.exists():
        raise FileNotFoundError(
            f"{RAW_MOVIES} not found. Run `python scripts/download_data.py` first."
        )
    return pd.read_json(RAW_MOVIES, lines=True)


if __name__ == "__main__":
    build_reviews_parquet()


# ---------------------------------------------------------------------------
# Movie-level splits (M3)
# ---------------------------------------------------------------------------
#
# Every review of a given movie lands in exactly one of train / val / test. The
# assignment is written to data/splits/movie_split_v1.csv and committed, so the
# test set is frozen: a future challenger model is judged on exactly the same
# movies as the champion, even if the code that made the split changes.

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MOVIE_SPLIT_FILE = SPLITS_DIR / "movie_split_v1.csv"
SPLIT_SEED = 42
SPLIT_FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}


def make_movie_split(
    movie_ids: list[str] | pd.Series,
    seed: int = SPLIT_SEED,
    fractions: dict[str, float] = SPLIT_FRACTIONS,
) -> pd.DataFrame:
    """Assign each movie to a split. Deterministic for a given seed and id set."""
    import numpy as np

    unique = sorted(set(movie_ids))
    order = np.random.default_rng(seed).permutation(len(unique))
    shuffled = [unique[i] for i in order]
    n_train = round(len(shuffled) * fractions["train"])
    n_val = round(len(shuffled) * fractions["val"])
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * (len(shuffled) - n_train - n_val)
    return pd.DataFrame({"movie_id": shuffled, "split": labels}).sort_values("movie_id")


def load_movie_split(create: bool = True) -> pd.DataFrame:
    """Read the frozen movie split, creating it from the dataset if absent."""
    if MOVIE_SPLIT_FILE.exists():
        return pd.read_csv(MOVIE_SPLIT_FILE, dtype={"movie_id": "string", "split": "string"})
    if not create:
        raise FileNotFoundError(MOVIE_SPLIT_FILE)
    split = make_movie_split(load_reviews(columns=["movie_id"])["movie_id"])
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split.to_csv(MOVIE_SPLIT_FILE, index=False)
    return split


def load_labelled(columns: list[str] | None = None) -> pd.DataFrame:
    """Reviews with a `split` column and a model-ready `text` column.

    `text` is title + "\\n" + body (docs/tokenizer.md §1). `label` is 0/1.
    """
    from veil.preprocess import compose

    base = ["movie_id", "is_spoiler", "review_text", "review_summary"]
    wanted = list(dict.fromkeys(base + (columns or [])))
    df = load_reviews(columns=wanted)
    split = load_movie_split()
    df = df.merge(split, on="movie_id", how="left", validate="many_to_one")
    if df["split"].isna().any():
        raise ValueError("some movies are missing from the frozen split file")
    df["text"] = [compose(t, b) for t, b in zip(df["review_summary"], df["review_text"], strict=True)]
    df["label"] = df["is_spoiler"].astype("int8")
    return df
