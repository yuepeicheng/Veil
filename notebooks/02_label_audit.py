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
# # 02 · Label audit (M9)
#
# The labels are reviewers ticking IMDb's "contains spoilers" box on their own reviews. This
# notebook reads the outputs of `python -m veil.audit` and shows what confident learning found.
# The hand-review half is in `data/audit/` and is scored with `python -m veil.audit --score`.

# %%
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from veil.data import load_labelled

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
audit = json.loads((ROOT / "docs/results/label_audit.json").read_text())
cl = audit["confident_learning"]
print(f"flagged {cl['n_flagged']:,} of {cl['n_train']:,} training labels ({cl['flagged_share']:.1%})")
print(f"  given 'spoiler' but likely not: {cl['flagged_given_spoiler']:,}")
print(f"  given 'not' but likely spoiler: {cl['flagged_given_not_spoiler']:,}")
print(f"P(true spoiler | label not)  ≈ {cl['estimated_P_true_spoiler_given_label_not']:.3f}")
print(f"P(true not | label spoiler)  ≈ {cl['estimated_P_true_not_given_label_spoiler']:.3f}")

# %% [markdown]
# ## Does removing flagged labels help?
#
# Measured on the **original** test labels, which carry the same kind of noise. A gain here
# would be weak evidence; no gain is not evidence that cleaning fails.

# %%
rows = [{"training set": k, "n_train": v["n_train"], "test PR-AUC": v["test_original_labels"]["pr_auc"],
         "test F1": v["test_original_labels"]["f1"]} for k, v in audit["retrain"].items()]
rows += [{"training set": f"drop top {r['removed_share_of_train']:.0%}", "n_train": cl["n_train"] - r["removed"],
          "test PR-AUC": r["test_pr_auc"], "test F1": r["test_f1"]} for r in audit.get("prune_sweep", [])]
pd.DataFrame(rows).round(4)

# %% [markdown]
# ## The most confident flags
#
# Ranked by the out-of-fold probability the model gives the *dataset* label. Candidates for the
# "three clearly wrong labels" in the write-up, after a person reads them in full.

# %%
oof = pd.read_parquet(ROOT / "data/processed/oof_lr_train.parquet")
train = load_labelled().query("split == 'train'").reset_index(drop=True)
oof["p_given_label"] = np.where(oof["label"] == 1, oof["oof_proba"], 1 - oof["oof_proba"])
for label in (0, 1):
    print(f"\n===== dataset label: {'spoiler' if label else 'not spoiler'} =====")
    for _, r in oof[oof["label"] == label].nsmallest(5, "p_given_label").iterrows():
        t = train.loc[int(r["row"])]
        print(f"\n[{t['movie_id']}] model p(spoiler) = {r['oof_proba']:.3f}")
        print(textwrap.fill(textwrap.shorten(t["text"].replace("\n", " | "), 600), 100))

# %% [markdown]
# ## Hand review

# %%
hand = ROOT / "docs/results/label_audit_hand.json"
print(hand.read_text() if hand.exists() else "not yet measured: fill data/audit/audit_sheet.csv first")
