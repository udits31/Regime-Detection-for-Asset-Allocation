"""Tests for the simulation study (synthetic data)."""
import ast
import re

import numpy as np
import pandas as pd
import pytest

from regime_eval import simulation as sim
from regime_eval.config import ROOT
from regime_eval.filter import forward_filter_from_log_emission


@pytest.fixture(scope="module")
def data():
    prices, truth = sim.make_synthetic(1)          # the check seed, not part of the study
    F = sim.regime_features(prices)
    return F, truth.reindex(F.index).to_numpy()


def _audited(*names):
    """Run functions straight out of the audited script, without importing the rest of it."""
    src = (ROOT / "deepregime" / "run_pipeline_v2.py").read_text(encoding="utf-8")
    ns = {"np": np, "pd": pd}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(ast.get_source_segment(src, node), ns)
    return [ns[n] for n in names]


def test_generator_and_features_match_the_audited_code():
    make, build, pick = _audited("make_synthetic", "build_features", "get_regime_features")
    theirs = make()
    ours, truth = sim.make_synthetic(2024)
    pd.testing.assert_frame_equal(ours, theirs, check_exact=True)
    pd.testing.assert_frame_equal(sim.regime_features(ours), pick(build(theirs)), check_exact=True)
    assert sim.regime_features(ours).shape == (1816, 20)
    assert set(truth) == set(sim.REGIMES)


def test_parameter_count():
    assert sim.n_params(7, 20, "full") == (1652, 1658)
    assert sim.n_params(7, 20, "diag") == (322, 328)


@pytest.mark.parametrize("cov", ["full", "diag"])
def test_filter_matches_library_on_last_day_and_likelihood(data, cov):
    X = data[0].to_numpy()[:600]
    m = sim.fit(X, 3, cov, 20, [0])
    probs, ll = sim.filtered(m, X)
    Z = (X - m["mu"]) / m["sd"]
    assert ll == pytest.approx(m["model"].score(Z), rel=1e-9)
    np.testing.assert_allclose(probs[-1], m["model"].predict_proba(Z)[-1], atol=1e-8)
    np.testing.assert_allclose(sim.filtered(m, X[:400])[0], probs[:400], atol=1e-12)
    ordinary, ll2 = forward_filter_from_log_emission(sim.log_emission(m, X), m["model"].startprob_, m["model"].transmat_)
    np.testing.assert_allclose(probs, ordinary, atol=1e-9)
    assert ll == pytest.approx(ll2, rel=1e-10)


def test_walk_forward_labels_do_not_use_later_rows(data):
    F, _ = data
    s = sim.load_sim_settings()
    s["fit"] = {**s["fit"], "detector_n_iter": 10}
    full, _ = sim.walk_forward_labels(F.iloc[:1000], 4, s)
    cut, _ = sim.walk_forward_labels(F.iloc[:930], 4, s)
    assert list(full[:930]) == list(cut)
    assert all(x == "" for x in full[:755]) and all(x != "" for x in full[755:])


def test_weights_costs_and_lag():
    ret = np.array([0.0, 0.01, -0.02, 0.03])
    w = np.array([0.5, 0.5, 1.0, 1.0])
    r = sim.evaluate(w, ret, 1, 0.0, 10)
    net = np.array([0.005, -0.02 - 0.0005, 0.03])
    assert r["cagr"] == pytest.approx(np.prod(1 + net) ** (252 / 3) - 1)
    assert r["turnover"] == pytest.approx(0.5 / (3 / 252))
    assert list(sim.lag(np.array([1, 2, 3]))) == [1, 1, 2]
    table = sim.load_sim_settings()["E2"]["weights"]
    assert [sim.weight_of(x, table) for x in ("Bull", "Recov", "Recovery", "Bear", "Crisis", "Sideways", "High Volatility")] \
        == [0.7, 0.7, 0.7, 0.2, 0.1, 0.45, 0.45]


def test_state_labels_follow_the_audited_rule(data):
    F, _ = data
    states = np.arange(len(F)) % 5
    src = (ROOT / "deepregime" / "models" / "hmm_regime_detector.py").read_text(encoding="utf-8")
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef))
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_label_states")
    ns = {"np": np, "pd": pd, "Dict": dict, "_SUFFIX": ["", " II", " III", " IV"], "_REGIME_PRIORITY": [
        "Crisis / Panic", "Bear Market", "High Volatility", "Sideways / Range-bound", "Recovery", "Bull Market"]}
    code = "\n".join(line[4:] for line in src.splitlines()[fn.lineno - 1:fn.end_lineno])
    exec(code, ns)
    theirs = ns["_label_states"](None, F, states)
    ours = sim.label_states(F, states, 5)
    assert {k: re.match(r"[A-Za-z]+", v).group() for k, v in theirs.items()} \
        == {k: re.match(r"[A-Za-z]+", v).group() for k, v in ours.items()}


def test_singular_covariance_gets_the_library_ridge():
    from hmmlearn.stats import log_multivariate_normal_density
    from types import SimpleNamespace
    x = np.random.default_rng(0).normal(size=(50, 2))
    cov = np.array([[[1.0, 1.0], [1.0, 1.0]], [[2.0, 0.5], [0.5, 1.0]]])
    means = np.zeros((2, 2))
    m = {"mu": 0.0, "sd": 1.0, "model": SimpleNamespace(n_components=2, means_=means, covars_=cov)}
    np.testing.assert_allclose(sim.log_emission(m, x), log_multivariate_normal_density(x, means, cov, "full"), rtol=1e-9)
    assert [sim.factor(c)[1] for c in cov] == [True, False]


def test_recovery_scores_on_a_known_case():
    truth = np.array(["Bull"] * 6 + ["Bear"] * 4)
    states = np.array([0] * 5 + [1] * 5)
    scores, conf = sim.recovery(states, truth, 2)
    assert scores["Bull"]["recall"] == pytest.approx(5 / 6) and scores["Bull"]["precision"] == 1
    assert scores["Bear"]["recall"] == 1 and scores["Bear"]["precision"] == pytest.approx(4 / 5)
    assert np.sum(conf) == 10


@pytest.mark.slow
def test_reproduces_the_registered_log_likelihood():
    """The audited registry stores a 7-state model with log-likelihood -1492.8279, from this generator."""
    X = sim.regime_features(sim.make_synthetic(2024)[0]).to_numpy()
    assert sim.fit(X, 7, "full", 300, [42])["loglik"] == pytest.approx(-1492.8279, abs=1e-3)
