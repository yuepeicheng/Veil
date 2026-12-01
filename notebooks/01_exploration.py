# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 · Exploring the IMDb Spoiler Dataset (M1)
#
# Questions this notebook answers, in order:
#
# 1. How many reviews, and what share are spoilers? (Sets the metric: accuracy is misleading.)
# 2. Which column groups reviews by movie, and how uneven are the groups? (Sets the split.)
# 3. How long are reviews? (Sets text caps in the API and the extension's latency budget.)
# 4. Which words separate the classes? (A first look at what a linear model will learn.)
# 5. Is there anything in the text that will not exist on a live IMDb page? (Train/serve skew.)
#
# Source: `data/processed/reviews.parquet`, built by `python -m veil.data`.

# %%
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from veil.data import load_movie_split, load_reviews
from veil.preprocess import tokenize

df = load_reviews()
print(df.shape)
df.head(3)

# %% [markdown]
# ## 1. Class balance

# %%
share = df["is_spoiler"].mean()
print(f"reviews: {len(df):,}   spoilers: {df['is_spoiler'].sum():,} ({share:.1%})")
print(f"accuracy of a model that blurs nothing: {1 - share:.1%}")

# %% [markdown]
# About 26% of reviews are spoilers, so "never blur" already scores ~74% accuracy. Headline
# metrics are therefore precision-recall AUC and F1 on the spoiler class.
#
# ## 2. Grouping by movie
#
# The grouping column is `movie_id` (IMDb `tt…` ids).

# %%
per_movie = df.groupby("movie_id").agg(n=("is_spoiler", "size"), spoiler_rate=("is_spoiler", "mean"))
print(f"movies: {len(per_movie):,}")
print(per_movie["n"].describe().round(1))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(per_movie["n"], bins=60)
ax[0].set(title="Reviews per movie", xlabel="reviews", ylabel="movies")
ax[1].hist(per_movie["spoiler_rate"], bins=40)
ax[1].set(title="Spoiler rate per movie", xlabel="share of reviews flagged", ylabel="movies")
plt.tight_layout()

# %% [markdown]
# Groups are uneven (a few movies have thousands of reviews), and spoiler rates vary by movie,
# from 0% to 65%. Both are reasons to split by movie: a random split would put reviews of the same
# film on both sides and let the model memorise character names.
#
# The frozen split (`data/splits/movie_split_v1.csv`):

# %%
split = load_movie_split()
merged = df[["movie_id", "is_spoiler"]].merge(split, on="movie_id")
merged.groupby("split").agg(
    reviews=("is_spoiler", "size"), spoiler_rate=("is_spoiler", "mean"), movies=("movie_id", "nunique")
).round(3)

# %% [markdown]
# ## 3. Review length

# %%
chars = df["review_text"].str.len()
tokens = df["review_text"].sample(20_000, random_state=0).map(lambda t: len(tokenize(t)))
print(chars.describe().round(0))
print("tokens per review (20k sample):", tokens.describe().round(0).to_dict())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for label, part in df.groupby("is_spoiler"):
    ax[0].hist(part["review_text"].str.len().clip(upper=8000), bins=80, alpha=0.6, density=True,
               label="spoiler" if label else "not spoiler")
ax[0].set(title="Review length (chars, clipped at 8000)", xlabel="characters")
ax[0].legend()
ax[1].hist(df["review_summary"].str.len().clip(upper=150), bins=60)
ax[1].set(title="Title length (chars)", xlabel="characters")
plt.tight_layout()
print("median chars, spoiler vs not:",
      df.groupby("is_spoiler")["review_text"].apply(lambda s: s.str.len().median()).to_dict())

# %% [markdown]
# Spoiler reviews are longer on average. The longest review is ~15,000 characters, so the API's
# 20,000-character cap never truncates a real review.
#
# ## 4. Words that separate the classes
#
# Smoothed log-odds of each token appearing in a spoiler vs non-spoiler review, on a 100k sample,
# using the project tokeniser.

# %%
sample = df.sample(100_000, random_state=1)
doc_freq = {True: Counter(), False: Counter()}
for text, label in zip(sample["review_text"], sample["is_spoiler"], strict=True):
    doc_freq[label].update(set(tokenize(text)))
n_pos, n_neg = sample["is_spoiler"].sum(), (~sample["is_spoiler"]).sum()
vocab = [w for w in set(doc_freq[True]) | set(doc_freq[False])
         if doc_freq[True][w] + doc_freq[False][w] >= 200]
log_odds = pd.Series({
    w: np.log((doc_freq[True][w] + 1) / (n_pos + 2)) - np.log((doc_freq[False][w] + 1) / (n_neg + 2))
    for w in vocab
}).sort_values()
print("most spoiler-ish:", ", ".join(log_odds.index[::-1][:30]))
print("least spoiler-ish:", ", ".join(log_odds.index[:30]))

# %% [markdown]
# Two kinds of signal show up:
#
# - **Plot events:** deaths, killing, endings, twists.
# - **Self-labelling:** "spoiler", "spoilers", "warning". Reviewers who flag their own review often
#   say so in the text. That is real signal on this dataset, but it is the easy case: a review that
#   announces its spoiler is not the one that ambushes a reader. Section 5 and the results
#   write-up measure how much the model leans on it.
#
# ## 5. Train/serve skew checks
#
# Things in the dataset text that may not exist on a live page.

# %%
patterns = {
    "contains 'spoil'": r"spoil",
    "HTML tag": r"<[a-z/][^>]*>",
    "HTML entity": r"&[a-z]+;|&#\d+;",
    "URL": r"https?://|www\.",
    "newline": r"\n",
}
skew = {name: float(df["review_text"].str.contains(p, flags=re.I, regex=True).mean()) for name, p in patterns.items()}
pd.Series(skew).map("{:.2%}".format)

# %%
print("spoiler rate when the text contains 'spoil':",
      round(df.loc[df["review_text"].str.contains("spoil", case=False), "is_spoiler"].mean(), 3))
print("spoiler rate otherwise:",
      round(df.loc[~df["review_text"].str.contains("spoil", case=False), "is_spoiler"].mean(), 3))
print("exact duplicate review texts:", int(df["review_text"].duplicated().sum()))
print("date range:", df["review_date"].min().date(), "to", df["review_date"].max().date())

# %% [markdown]
# Takeaways for the model:
#
# - Split by movie (D4), and report PR-AUC and F1, not accuracy.
# - Keep the title: it is visible on the page and costs nothing.
# - Self-labelling words are strong features; report metrics with and without them so the headline
#   number is not mostly "the reviewer told us".
# - Reviews end in 2018. Newer slang and franchises will be under-represented (see the drift monitor).
