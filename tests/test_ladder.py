"""Checks for the protocol ladder: smoothing, same-day alignment, and P3 causality."""
import warnings

import numpy as np
import pandas as pd
import pytest

from regime_eval import backtest as bt
from regime_eval import hmm as hmm_mod
from regime_eval.ladder import same_day, smoothed_probs


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(3)
    X = np.concatenate([rng.normal(0, 1, (300, 2)), rng.normal(2, 0.5, (200, 2)), rng.normal(0, 1, (300, 2))])
    return hmm_mod.fit_hmm(X, 2, [0, 1]), X


def test_smoothed_matches_hmmlearn(fitted):
    from hmmlearn.hmm import GaussianHMM
    model, X = fitted
    m = GaussianHMM(n_components=2, covariance_type="diag")
    m.n_features = X.shape[1]
    m.startprob_, m.transmat_ = model["startprob"], model["transmat"]
    m.means_, m.covars_ = model["means"], model["variances"]
    Z = (X - model["scaler_mean"]) / model["scaler_std"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = m.predict_proba(Z)
    np.testing.assert_allclose(smoothed_probs(model, X), expected, atol=1e-8)


def test_smoothed_equals_filtered_on_last_day_only(fitted):
    model, X = fitted
    s = smoothed_probs(model, X)
    f, _ = hmm_mod.filter_with(model, X)
    np.testing.assert_allclose(s[-1], f[-1], atol=1e-10)
    assert np.abs(s[:-1] - f[:-1]).max() > 1e-3      # earlier days use the future


def test_same_day_shift_puts_weight_on_the_same_days_return():
    days = pd.bdate_range("2020-01-01", periods=12)
    w = pd.Series(np.linspace(0.2, 0.8, 12), days)
    returns = pd.DataFrame({"equity_ret": 0.0, "gold_ret": 0.0, "cash_ret": 0.0}, index=days)
    tg = pd.DataFrame({"equity": same_day(w, days), "gold": 0.0})
    out = bt.run_backtest(tg, returns, 0.0, "band", band=0.0)
    held = out["w_equity"]
    np.testing.assert_allclose(held.iloc[2:].to_numpy(), w.iloc[2:].to_numpy())
