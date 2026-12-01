"""Champion/challenger rules, feedback hygiene, promotion and rollback (no dataset needed)."""

import json

import numpy as np
import pytest

from veil.export import pipeline_to_dict, round_pipeline, write_model
from veil.features import build_linear_pipeline
from veil.retrain import Exam, decide, examine, promote, rollback, usable_feedback
from veil.scoring import LinearModel


def exam(f1, pr_auc=0.6, size=1_000_000, latency=1.0, version="v"):
    return Exam(version, 0.5, {"f1": f1, "pr_auc": pr_auc}, size, latency)


def test_promotes_only_on_margin_and_budgets():
    champ = exam(0.560, version="old")
    assert decide(champ, exam(0.570)).promote
    assert not decide(champ, exam(0.562)).promote  # below margin
    assert not decide(champ, exam(0.570, pr_auc=0.59)).promote  # PR-AUC dropped
    assert not decide(champ, exam(0.570, size=9_000_000)).promote  # too big
    assert not decide(champ, exam(0.570, latency=80.0)).promote  # too slow
    assert not decide(champ, exam(0.500)).promote


def test_feedback_dedup_conflicts_and_exam_leak():
    rows = [
        {"text": "a twist", "user_label": True},
        {"text": "a twist", "user_label": True},
        {"text": "contested", "user_label": True},
        {"text": "contested", "user_label": False},
        {"text": "from the test set", "user_label": True},
        {"text": "  ", "user_label": False},
        {"text": "fine", "user_label": False},
    ]
    df, stats = usable_feedback(rows, exam_texts={"from the test set"})
    assert sorted(df["text"]) == ["a twist", "fine"]
    assert stats == {"received": 7, "conflicting_texts_dropped": 1, "in_exam_splits_dropped": 1, "usable": 2}


def test_empty_feedback():
    df, stats = usable_feedback([], exam_texts=set())
    assert len(df) == 0 and stats["usable"] == 0


def _model(path, texts, labels, version):
    pipe = round_pipeline(build_linear_pipeline(max_features=100, min_df=1).fit(texts, labels))
    write_model(pipeline_to_dict(pipe, 0.5, version), path)
    return path


TEXTS = ["he dies at the end", "the twist is she was dead", "the killer is his brother",
         "great acting", "lovely music", "fun with friends"]
LABELS = np.array([1, 1, 1, 0, 0, 0])


def test_examine_promote_rollback_round_trip(tmp_path):
    champ = _model(tmp_path / "champion.json", TEXTS, LABELS, "champ-1")
    chall = _model(tmp_path / "challenger.json", TEXTS, LABELS, "chall-2")
    ext = tmp_path / "ext.json"
    ext.write_bytes(champ.read_bytes())
    data = (TEXTS, LABELS)
    d = decide(examine(champ, data, data), examine(chall, data, data), margin=-1.0)
    assert d.promote
    reg, arch = tmp_path / "registry.json", tmp_path / "archive"
    promote(chall, d, champion_path=champ, extension_path=ext, registry_path=reg, archive_dir=arch)
    assert LinearModel.load(champ).model_version == "chall-2"
    assert ext.read_bytes() == champ.read_bytes()
    assert (arch / "champ-1" / "model.json").exists()
    rollback("champ-1", champion_path=champ, extension_path=ext, registry_path=reg, archive_dir=arch)
    assert LinearModel.load(champ).model_version == "champ-1"
    history = json.loads(reg.read_text())["history"]
    assert [h["event"] for h in history] == ["promoted", "rollback"]
    with pytest.raises(FileNotFoundError):
        rollback("missing", champion_path=champ, extension_path=None, registry_path=reg, archive_dir=arch)
