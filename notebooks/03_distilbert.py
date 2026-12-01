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
# # 03 · DistilBERT comparison (M8): run on a free GPU (Kaggle or Colab)
#
# **Status: written but not yet run.** It needs a GPU and `torch`/`transformers`/`onnxruntime`,
# none of which are project dependencies. Results go to `distilbert.json` in the same shape as
# `docs/results/lr.json`, so `python -m veil.report` can add a row once you copy it into
# `docs/results/`.
#
# Kaggle setup: New notebook -> Add input -> dataset `rmisra/imdb-spoiler-dataset`;
# Settings -> Accelerator GPU T4 x2 (one is used); Internet on (to fetch the frozen split).
#
# Protocol, matching the linear model:
# - same frozen movie-level split (`data/splits/movie_split_v1.csv` from the repo)
# - same input text: `title + "\n" + body`
# - fine-tune on a seeded subsample of the training split (full fine-tuning is hours on a T4)
# - threshold chosen on validation, metrics on the full test split
# - reviews longer than 512 tokens are scored in overlapping chunks; the review score is the max

# %%
# !pip -q install onnx onnxruntime  # transformers and torch are preinstalled on Kaggle/Colab
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

SEED = 42
N_TRAIN = 100_000  # subsample of the 455,850 training reviews
N_VAL = 20_000     # subsample for threshold choice
MAX_LEN = 512
STRIDE = 128       # overlap between chunks at inference
EPOCHS = 1
BATCH = 32
LR = 3e-5
MODEL = "distilbert-base-uncased"
SPLIT_URL = "https://raw.githubusercontent.com/yuepeicheng/Veil/main/data/splits/movie_split_v1.csv"
torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

# %%
raw = next(Path("/kaggle/input").rglob("IMDB_reviews.json")) if Path("/kaggle/input").exists() \
    else Path("IMDB_reviews.json")
df = pd.read_json(raw, lines=True)[["movie_id", "is_spoiler", "review_text", "review_summary"]]
split = pd.read_csv(SPLIT_URL)
df = df.merge(split, on="movie_id", how="left", validate="many_to_one")
assert df["split"].notna().all()
df["text"] = df["review_summary"].fillna("") + "\n" + df["review_text"].fillna("")
df["label"] = df["is_spoiler"].astype(int)
print(df.groupby("split")["label"].agg(["size", "mean"]))

train = df[df["split"] == "train"].sample(N_TRAIN, random_state=SEED)
val = df[df["split"] == "val"].sample(N_VAL, random_state=SEED)
test = df[df["split"] == "test"]

# %%
tok = AutoTokenizer.from_pretrained(MODEL)


class Head(Dataset):
    """Training uses the first 512 tokens of each review."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.enc = tok(frame["text"].tolist(), truncation=True, max_length=MAX_LEN)
        self.y = frame["label"].to_numpy()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict:
        return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i],
                "labels": int(self.y[i])}


def collate(batch: list[dict]) -> dict:
    return tok.pad(batch, return_tensors="pt")


model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)
pos = train["label"].mean()
weights = torch.tensor([1.0, (1 - pos) / pos], device=device)  # same balancing idea as the LR
loader = DataLoader(Head(train), batch_size=BATCH, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * len(loader) * EPOCHS), len(loader) * EPOCHS)
scaler = torch.amp.GradScaler()
t0 = time.time()
model.train()
for epoch in range(EPOCHS):
    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 200 == 0:
            print(f"epoch {epoch} step {step}/{len(loader)} loss {loss.item():.4f} {time.time() - t0:.0f}s")
train_seconds = time.time() - t0

# %%
@torch.no_grad()
def score(texts: list[str], batch_chunks: int = 64) -> np.ndarray:
    """Max spoiler probability over overlapping 512-token chunks of each review."""
    model.eval()
    enc = tok(texts, truncation=True, max_length=MAX_LEN, stride=STRIDE, return_overflowing_tokens=True,
              padding=False)
    owner = np.array(enc["overflow_to_sample_mapping"])
    probs = np.zeros(len(owner))
    for start in range(0, len(owner), batch_chunks):
        part = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]}
                for i in range(start, min(start + batch_chunks, len(owner)))]
        b = {k: v.to(device) for k, v in tok.pad(part, return_tensors="pt").items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            probs[start:start + len(part)] = torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy()
    out = np.zeros(len(texts))
    np.maximum.at(out, owner, probs)
    return out


p_val = score(val["text"].tolist())
p_test = score(test["text"].tolist())
prec, rec, thr = precision_recall_curve(val["label"], p_val)
f1s = np.where(prec[:-1] + rec[:-1] > 0, 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1]), 0)
threshold = float(thr[int(np.argmax(f1s))])
pred = (p_test >= threshold).astype(int)
y = test["label"].to_numpy()
metrics = {"n": int(len(y)), "pr_auc": float(average_precision_score(y, p_test)), "threshold": threshold,
           "f1": float(f1_score(y, pred)), "precision": float(precision_score(y, pred)),
           "recall": float(recall_score(y, pred))}
print(metrics)

# %% [markdown]
# ## Export to ONNX, quantise, and measure CPU latency and size
#
# Latency is measured on CPU, one review at a time, because the question is whether this could run
# in a browser instead of the 0.1 ms linear model.

# %%
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

model.eval().to("cpu").float()
dummy = tok(["a spoiler test"], return_tensors="pt")
torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]), "distilbert.onnx",
                  input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}},
                  opset_version=17)
quantize_dynamic("distilbert.onnx", "distilbert.int8.onnx", weight_type=QuantType.QInt8)
sess = ort.InferenceSession("distilbert.int8.onnx", providers=["CPUExecutionProvider"])
sample = test["text"].sample(200, random_state=SEED).tolist()
times = []
for text in sample:
    t = time.perf_counter()
    e = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="np")
    sess.run(None, {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]})
    times.append((time.perf_counter() - t) * 1000)

# Quantised-model F1 on a 5,000-review test subsample (full test on CPU is slow).
sub = test.sample(5000, random_state=SEED)
q_probs = []
for text in sub["text"]:
    e = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="np")
    logits = sess.run(None, {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]})[0][0]
    q_probs.append(float(np.exp(logits[1]) / np.exp(logits).sum()))
q_f1 = float(f1_score(sub["label"], np.array(q_probs) >= threshold))

result = {
    "model": "distilbert", "base": MODEL, "split": "movie-level (data/splits/movie_split_v1.csv)",
    "n_train_subsample": N_TRAIN, "epochs": EPOCHS, "max_len": MAX_LEN, "stride": STRIDE,
    "train_seconds_gpu": round(train_seconds, 1), "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    "threshold_source": "max F1 on a 20k validation subsample", "test": metrics,
    "test_scoring": "fp16 GPU, max over 512-token chunks",
    "onnx_int8_bytes": Path("distilbert.int8.onnx").stat().st_size,
    "onnx_fp32_bytes": Path("distilbert.onnx").stat().st_size,
    "onnx_int8_cpu_latency_ms_per_review_first_512_tokens": {
        "median": float(np.median(times)), "p95": float(np.percentile(times, 95)), "n": len(times)},
    "onnx_int8_f1_on_5000_test_subsample_first_chunk_only": q_f1,
}
Path("distilbert.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
