"""Tests for the robustness checks."""
import numpy as np
import pytest

from regime_eval import checks
from regime_eval import hmm as hmm_mod
from regime_eval import hsmm as hsmm_mod


def _hmm(stay):
    k = len(stay)
    T = np.full((k, k), 0.0)
    for j in range(k):
        T[j] = (1 - stay[j]) / (k - 1)
        T[j, j] = stay[j]
    return {"n_states": k, "startprob": np.full(k, 1 / k), "transmat": T, "means": np.arange(k, dtype=float)[:, None] * 0.5,
            "variances": np.ones((k, 1)), "scaler_mean": np.zeros(1), "scaler_std": np.ones(1)}


def test_geometric_semi_markov_equals_hmm_until_the_cap_and_everywhere_without_it():
    x = np.random.default_rng(0).normal(size=(400, 1))
    m = _hmm([0.995, 0.99, 0.98])                       # long regimes, so that the cap matters
    plain, ll = hmm_mod.filter_with(m, x)
    free, ll_free = hsmm_mod.hsmm_filter(checks.as_hsmm(m, 401), x)
    np.testing.assert_allclose(free, plain, atol=1e-10)
    assert ll_free == pytest.approx(ll, abs=1e-8)
    capped, _ = hsmm_mod.hsmm_filter(checks.as_hsmm(m, 100), x)
    np.testing.assert_allclose(capped[:100], plain[:100], atol=1e-10)      # no regime can reach the cap before day 100
    assert np.abs(capped[100:] - plain[100:]).max() > 1e-3


@pytest.mark.parametrize("process", ["independent normal", "volatility clustering"])
def test_simulated_returns_have_the_stated_moments(process):
    c = {**checks.load_checks()["bootstrap_coverage"], "days": 400_000}
    x = checks.simulate_excess(process, (0.6, 0.4), c, np.random.default_rng(1))
    np.testing.assert_allclose(x.std(axis=0) * np.sqrt(252), c["annual_vol"], rtol=0.03)
    assert np.corrcoef(x.T)[0, 1] == pytest.approx(c["correlation"], abs=0.02)
    sharpe = x.mean(axis=0) / x.std(axis=0) * np.sqrt(252)
    np.testing.assert_allclose(sharpe, [0.6, 0.4], atol=0.12)              # about 4 standard errors
    sq = (x[:, 1] - x[:, 1].mean()) ** 2
    dependence = np.corrcoef(sq[1:], sq[:-1])[0, 1]
    assert (dependence > 0.05) == (process == "volatility clustering")


def test_blocks_match_the_reported_walk_forward():
    import pandas as pd
    from regime_eval.data import PANEL_PATH
    if not PANEL_PATH.exists():
        pytest.skip("needs the data cache")
    panel = pd.read_csv(PANEL_PATH, index_col="date", parse_dates=True)
    feats, blocks = checks.blocks_of(panel)
    rep = pd.read_csv(checks.REAL / "oos_signals_hsmm.csv", index_col="date", parse_dates=True)
    assert len(blocks) == rep["block"].nunique() == 47
    for b, s, e in blocks:
        assert list(feats.index[s:e]) == list(rep.index[rep["block"] == b])
