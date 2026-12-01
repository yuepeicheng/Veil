"""Drift monitor: quiet on in-distribution text, alerts on a deliberately shifted sample."""

import json

import numpy as np

from veil.drift import GOLDEN_DIR, check, psi, shift


def test_psi_is_zero_for_identical_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    edges = np.concatenate([[-np.inf], np.quantile(ref, np.linspace(0.1, 0.9, 9)), [np.inf]])
    assert psi(ref, ref, edges) < 1e-9
    assert psi(ref, ref + 1.0, edges) > 0.2


def test_demo_control_quiet_shifted_alerts():
    texts = [r["text"] for r in json.loads((GOLDEN_DIR / "reviews.json").read_text())["reviews"]]
    assert not check(texts)["alert"]
    shifted = check(shift(texts))
    assert shifted["alert"]
    assert shifted["signals"]["unseen_rate"]["alert"]
