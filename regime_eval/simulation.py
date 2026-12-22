"""Simulation study on SYNTHETIC data with known regimes (experiments E1-E3).

Nothing here describes a real market. Every series comes from the generator of
the earlier pipeline (`make_synthetic` in deepregime/run_pipeline_v2.py),
copied with the seed as a parameter and the true regimes returned.

    python -m regime_eval.simulation            read cached replications if present
    python -m regime_eval.simulation --refit    recompute everything

Settings: regime_eval/simulation_settings.toml. Outputs: results/synthetic/.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")              # one thread per worker process

import argparse
import hashlib
import json
import logging
import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, cholesky, solve_triangular
from scipy.special import logsumexp
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_rand_score

from regime_eval.config import ROOT
from regime_eval.runlog import append_log

logging.getLogger("hmmlearn").setLevel(logging.ERROR)     # its convergence notes; convergence is recorded instead
SETTINGS = Path(__file__).with_name("simulation_settings.toml")
OUT = ROOT / "results" / "synthetic"
REGIMES = ["Bull", "Sideways", "Bear", "Crisis", "Recov"]
HEADER = ("# SYNTHETIC DATA: generator of the earlier pipeline, seeds {seeds}, fixed regime calendar. "
          "Not market data and not evidence about any market. {note}\n")


def load_sim_settings() -> dict:
    with open(SETTINGS, "rb") as f:
        return tomllib.load(f)


def settings_hash() -> str:
    return hashlib.sha256(SETTINGS.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


# ── Generator and features, copied from the audited pipeline ─────────────────

def make_synthetic(seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Prices and true regimes. Identical to the audited generator at seed 2024."""
    rng = np.random.RandomState(seed)
    idx = pd.bdate_range("2016-01-01", "2024-01-01")
    N = len(idx)
    calendar = [
        ("Bull", 0, 200), ("Sideways", 200, 320), ("Bull", 320, 550),
        ("Sideways", 550, 620), ("Bear", 620, 720), ("Recov", 720, 820),
        ("Bull", 820, 900), ("Crisis", 900, 960), ("Recov", 960, 1100),
        ("Bull", 1100, 1350), ("Sideways", 1350, 1450), ("Bear", 1450, 1570),
        ("Sideways", 1570, 1650), ("Bull", 1650, N),
    ]
    P = {
        "Bull":     {"mu": 0.28/252, "sig": 0.12/252**.5, "vix": 14, "gb": -0.10},
        "Sideways": {"mu": 0.05/252, "sig": 0.15/252**.5, "vix": 18, "gb":  0.05},
        "Bear":     {"mu": -0.22/252, "sig": 0.23/252**.5, "vix": 32, "gb":  0.30},
        "Crisis":   {"mu": -0.45/252, "sig": 0.48/252**.5, "vix": 65, "gb":  0.50},
        "Recov":    {"mu": 0.38/252, "sig": 0.22/252**.5, "vix": 22, "gb": -0.05},
    }
    seq = ["Bull"] * N
    for nm, s, e in calendar:
        seq[s:min(e, N)] = [nm] * (min(e, N) - s)
    nr = np.zeros(N); gr = np.zeros(N); ur = np.zeros(N); vix = np.zeros(N)
    for i in range(N):
        p = P[seq[i]]
        z = rng.randn(4)
        nr[i] = p["mu"] + p["sig"] * z[0]
        gr[i] = 0.07/252 + p["gb"] * p["sig"] * z[0] + 0.12/252**.5 * z[1]
        ur[i] = (0.04 if seq[i] in ("Crisis", "Bear") else 0.02)/252 + 0.07/252**.5 * z[2]
        vix[i] = max(8, p["vix"] + 8*z[3] + (0 if i == 0 else 0.6*(vix[i-1]-p["vix"])))
    prices = pd.DataFrame({
        "nifty": 8500 * np.exp(np.cumsum(nr)), "gold": 1100 * np.exp(np.cumsum(gr)),
        "usdinr": 66 * np.exp(np.cumsum(ur)), "india_vix": np.clip(vix, 8, 90),
    }, index=idx)
    return prices, pd.Series(seq, index=idx, name="true_regime")


def regime_features(prices: pd.DataFrame) -> pd.DataFrame:
    """The 20 features the audited pipeline gives its regime models."""
    nifty = prices["nifty"]
    df = pd.DataFrame(index=nifty.index)
    ret = nifty.pct_change()
    df["returns"] = ret
    df["log_returns"] = np.log(nifty / nifty.shift(1))
    for w in [10, 20, 50, 200]:
        sma = nifty.rolling(w).mean()
        df[f"sma_{w}"] = sma
        df[f"price_vs_sma{w}"] = (nifty - sma) / (sma + 1e-10)
    df["golden_cross"] = (nifty.rolling(50).mean() > nifty.rolling(200).mean()).astype(float)
    d = nifty.diff()
    gain = d.clip(lower=0).rolling(14).mean()
    loss = (-d.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-10))
    df["rsi_regime"] = (df["rsi_14"] - 50) / 50
    ema12 = nifty.ewm(span=12).mean(); ema26 = nifty.ewm(span=26).mean()
    macd = ema12 - ema26; sig = macd.ewm(span=9).mean()
    df["macd_hist"] = (macd - sig) / (nifty.rolling(26).std() + 1e-10)
    for w in [5, 10, 20, 60]:
        df[f"vol_{w}d"] = ret.rolling(w).std() * np.sqrt(252)
    df["vol_ratio"] = df["vol_20d"] / (df["vol_60d"] + 1e-10)
    df["vol_percentile"] = df["vol_20d"].rolling(252).rank(pct=True)
    sma20 = nifty.rolling(20).mean(); std20 = nifty.rolling(20).std()
    df["bb_width"] = 2 * std20 / (sma20 + 1e-10)
    rm = nifty.cummax()
    df["drawdown"] = (nifty - rm) / (rm + 1e-10)
    df["sharpe_60d"] = (ret.rolling(60).mean() * 252) / (ret.rolling(60).std() * np.sqrt(252) + 1e-10)
    df["skew_20d"] = ret.rolling(20).skew()
    df["kurt_20d"] = ret.rolling(20).kurt()
    vix = prices["india_vix"]
    df["india_vix_norm"] = (vix - vix.rolling(252).mean()) / (vix.rolling(252).std() + 1e-10)
    df["india_vix_raw"] = vix
    df["usdinr_chg20d"] = prices["usdinr"].pct_change(20)
    df["gold_ret20d"] = prices["gold"].pct_change(20)
    df["gold_ret5d"] = prices["gold"].pct_change(5)
    norm_dd = (-df["drawdown"]).clip(0, 0.5) / 0.5
    hv = df["vol_20d"].rolling(252).mean().fillna(0.15)
    df["crisis_score"] = 0.5 * norm_dd + 0.5 * (df["vol_20d"] / (hv + 1e-10)).clip(0, 4) / 4
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df[["returns", "log_returns", "rsi_regime", "macd_hist", "price_vs_sma50", "price_vs_sma200",
               "golden_cross", "vol_20d", "vol_60d", "vol_ratio", "vol_percentile", "bb_width", "drawdown",
               "sharpe_60d", "skew_20d", "kurt_20d", "crisis_score", "india_vix_norm", "usdinr_chg20d",
               "gold_ret20d"]]


# ── Fitting, filtering, diagnostics ──────────────────────────────────────────

def fit(X: np.ndarray, n: int, covariance: str, n_iter: int, seeds: list[int]) -> dict | None:
    """Library fit on the given rows; best training log-likelihood over the seeds. None if every start fails."""
    from hmmlearn.hmm import GaussianHMM

    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)                  # same rule as scikit-learn's StandardScaler
    Z = (X - mu) / sd
    best = None
    for seed in seeds:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = GaussianHMM(n_components=n, covariance_type=covariance, n_iter=n_iter, random_state=seed)
            try:
                m.fit(Z)
                ll = float(m.score(Z))
            except Exception:
                continue
        if np.isfinite(ll) and (best is None or ll > best["loglik"]):
            best = {"model": m, "mu": mu, "sd": sd, "loglik": ll, "seed": seed,
                    "converged": bool(m.monitor_.iter < n_iter)}      # stopped before the limit; the library flag is also true at the limit
    return best


def factor(cov: np.ndarray) -> tuple[np.ndarray, bool]:
    """Cholesky factor, and whether the matrix was numerically singular.

    A singular matrix gets 1e-7 on its diagonal, exactly as hmmlearn does
    when it evaluates its own likelihood.
    """
    try:
        return cholesky(cov, lower=True), False
    except LinAlgError:
        return cholesky(cov + 1e-7 * np.eye(len(cov)), lower=True), True


def log_emission(m: dict, X: np.ndarray) -> np.ndarray:
    """(T, n) Gaussian log densities; covars_ is (n, d, d) for both covariance types."""
    Z = (X - m["mu"]) / m["sd"]
    out = np.empty((len(Z), m["model"].n_components))
    for j, (mean, cov) in enumerate(zip(m["model"].means_, m["model"].covars_)):
        L, _ = factor(cov)
        y = solve_triangular(L, (Z - mean).T, lower=True)
        out[:, j] = -0.5 * (y**2).sum(axis=0) - np.log(np.diag(L)).sum() - 0.5 * Z.shape[1] * np.log(2 * np.pi)
    return out


def filtered(m: dict, X: np.ndarray) -> tuple[np.ndarray, float]:
    """P(state on day t | rows up to day t) and the log-likelihood of X.

    Same recursion as regime_eval/filter.py, kept in logarithms: with 20
    features and transitions fitted at exactly zero, every reachable state can
    underflow on the ordinary scale.
    """
    log_b = log_emission(m, X)
    with np.errstate(divide="ignore"):
        log_start, log_A = np.log(m["model"].startprob_), np.log(m["model"].transmat_)
    out = np.empty_like(log_b)
    total, log_pred = 0.0, log_start
    for t in range(len(log_b)):
        if t > 0:
            log_pred = logsumexp(out[t - 1][:, None] + log_A, axis=0)
        joint = log_pred + log_b[t]
        c = logsumexp(joint)
        if not np.isfinite(c):
            raise FloatingPointError(f"Filter failed on row {t}")
        out[t] = joint - c
        total += c
    return np.exp(out), float(total)


def viterbi(m: dict, X: np.ndarray) -> np.ndarray:
    return m["model"].predict((X - m["mu"]) / m["sd"])


def n_params(n: int, d: int, covariance: str) -> tuple[int, int]:
    """(count used by the audited code, full count with the n-1 initial-state probabilities)."""
    cov = n * d * (d + 1) // 2 if covariance == "full" else n * d
    k = n * d + cov + n * (n - 1)
    return k, k + n - 1


def diagnostics(m: dict, states: np.ndarray) -> dict:
    """Worst covariance condition number and smallest state, in days."""
    n = m["model"].n_components
    return {"max_condition_number": float(max(np.linalg.cond(c) for c in m["model"].covars_)),
            "singular": any(factor(c)[1] for c in m["model"].covars_),
            "min_state_days": int(np.bincount(states, minlength=n).min())}


# ── Labels, weights, returns ─────────────────────────────────────────────────

LABELS = ["Crisis", "Bear", "High Volatility", "Sideways", "Recovery", "Bull"]      # worst to best


def label_states(F: pd.DataFrame, states: np.ndarray, n: int) -> dict[int, str]:
    """The audited detector's rule: rank states on return, volatility and drawdown, worst to best."""
    g = F[["returns", "vol_20d", "drawdown"]].groupby(states).mean()
    score = (g["returns"] * 252).rank() - g["vol_20d"].rank() - (-g["drawdown"]).rank()
    order = score.sort_values().index.tolist()
    out = {s: LABELS[min(int(r * len(LABELS) / len(order)), len(LABELS) - 1)] for r, s in enumerate(order)}
    return {s: out.get(s, "Unused") for s in range(n)}


def weight_of(label: str, w: dict) -> float:
    if label in ("Bull", "Recovery", "Recov"):
        return w["bull_or_recovery"]
    return {"Bear": w["bear"], "Crisis": w["crisis"]}.get(label, w["other"])


def evaluate(weights: np.ndarray, ret: np.ndarray, first: int, cash_annual: float, cost_bps: float) -> dict:
    """weights[t] is the equity weight earning ret[t]. Measured on rows `first` onward."""
    w, r = weights[first:], ret[first:]
    cash = cash_annual / 252
    change = np.abs(np.diff(w, prepend=w[0]))                       # the opening position is free
    net = w * r + (1 - w) * cash - change * cost_bps / 1e4
    ex = net - cash
    value = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.r_[1.0, value])[1:]
    years = len(net) / 252
    return {"sharpe": float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)), "cagr": float(value[-1] ** (1 / years) - 1),
            "max_drawdown": float((value / peak - 1).min()), "turnover": float(change.sum() / years)}


def lag(x: np.ndarray) -> np.ndarray:
    """Value of day t applied to day t+1; the first entry is never evaluated."""
    return np.r_[x[0], x[:-1]]


def recovery(states: np.ndarray, truth: np.ndarray, n: int) -> tuple[dict, list]:
    """Map each state to the true regime it overlaps most, then score each true regime."""
    count = np.array([[int(((states == s) & (truth == g)).sum()) for g in REGIMES] for s in range(n)])
    mapped = np.array(REGIMES)[count.argmax(axis=1)][states]
    conf = [[int(((truth == a) & (mapped == b)).sum()) for b in REGIMES] for a in REGIMES]
    scores = {}
    for i, g in enumerate(REGIMES):
        tp, actual, called = conf[i][i], sum(conf[i]), sum(row[i] for row in conf)
        prec = tp / called if called else 0.0
        rec = tp / actual if actual else float("nan")
        scores[g] = {"precision": prec, "recall": rec, "f1": 2 * tp / (actual + called) if actual + called else float("nan")}
    return scores, conf


# ── Experiments, one replication at a time ───────────────────────────────────

def run_e1(X, truth, s) -> list[dict]:
    T, d = X.shape
    rows = []
    for cov in s["E1"]["covariances"]:
        for n in s["E1"]["n_states"]:
            m = fit(X, n, cov, s["fit"]["sweep_n_iter"], s["E1"]["init_seeds"])
            if m is None:
                rows.append({"covariance": cov, "n": n, "failed": True})
                continue
            k_repo, k_full = n_params(n, d, cov)
            states = viterbi(m, X)
            rows.append({"covariance": cov, "n": n, "failed": False, "loglik": m["loglik"], "converged": m["converged"],
                         "bic_repo": -2 * T * m["loglik"] + k_repo * np.log(T),
                         "bic_corrected": -2 * m["loglik"] + k_full * np.log(T),
                         "bic_corrected_without_start": -2 * m["loglik"] + k_repo * np.log(T),
                         "ari": adjusted_rand_score(truth, states), **diagnostics(m, states)})
    return rows


def walk_forward_labels(F: pd.DataFrame, n: int, s: dict) -> tuple[np.ndarray, list[dict]]:
    """Filtered labels from expanding-window refits. Entry t uses rows up to t only; early rows are ''."""
    X, T = F.to_numpy(), len(F)
    first, step = s["E2"]["first_fit_days"], s["E2"]["refit_every_days"]
    out, info = np.full(T, "", dtype=object), []
    for start in range(first, T, step):
        m = fit(X[:start], n, s["fit"]["detector_covariance"], s["fit"]["detector_n_iter"], [s["fit"]["detector_seed"]])
        if m is None:
            raise RuntimeError(f"Fit failed on the first {start} rows")
        in_sample = viterbi(m, X[:start])
        names = label_states(F.iloc[:start], in_sample, n)
        end = min(start + step, T)
        states = filtered(m, X[:end])[0].argmax(axis=1)
        # The last training day's label earns the first day of the block.
        for t in range(start - 1 if start == first else start, end):
            out[t] = names[int(states[t])]
        info.append({"train_rows": start, "converged": m["converged"], **diagnostics(m, in_sample)})
    return out, info


def run_e2(F, truth, s) -> dict:
    X, ret = F.to_numpy(), F["returns"].to_numpy()
    e, w = s["E2"], s["E2"]["weights"]
    first = e["first_fit_days"]
    score = lambda weights: evaluate(weights, ret, first, e["cash_annual"], e["cost_bps"])
    to_w = lambda labels: np.array([weight_of(x, w) if x else np.nan for x in labels])
    out = {"Buy and hold": score(np.ones(len(X))), "Oracle": score(lag(to_w(truth)))}
    extra = {}
    for n in e["n_states"]:
        m = fit(X, n, s["fit"]["detector_covariance"], s["fit"]["detector_n_iter"], [s["fit"]["detector_seed"]])
        if m is None:
            raise RuntimeError("Full-sample fit failed")
        smooth, filt = viterbi(m, X), filtered(m, X)[0].argmax(axis=1)
        names = label_states(F, smooth, n)
        w_smooth, w_filt = to_w([names[int(x)] for x in smooth]), to_w([names[int(x)] for x in filt])
        wf, refits = walk_forward_labels(F, n, s)
        out[f"P0, n = {n}"] = score(w_smooth)
        out[f"P1, n = {n}"] = score(lag(w_smooth))
        out[f"P2, n = {n}"] = score(lag(w_filt))
        out[f"P3, n = {n}"] = score(lag(to_w(wf)))
        rs, cs = recovery(smooth, truth, n)
        rf, cf = recovery(filt, truth, n)
        ev = slice(first, None)
        extra[str(n)] = {
            "loglik": m["loglik"], **diagnostics(m, smooth), "refits": refits,
            "recovery_smoothed": rs, "confusion_smoothed": cs, "recovery_filtered": rf, "confusion_filtered": cf,
            "ari_smoothed_eval": adjusted_rand_score(truth[ev], smooth[ev]),
            "ari_filtered_eval": adjusted_rand_score(truth[ev], filt[ev]),
            "ari_walkforward_labels_eval": adjusted_rand_score(truth[ev], wf[ev].astype(str)),
        }
    return {"performance": out, "detail": extra}


def run_e3(X, s) -> list[dict]:
    n_fit = int(round(len(X) * s["E3"]["train_fraction"]))
    n_out, rows = len(X) - n_fit, []
    for cov in s["E3"]["covariances"]:
        for n in s["E3"]["n_states"]:
            m = fit(X[:n_fit], n, cov, s["fit"]["sweep_n_iter"], s["E3"]["init_seeds"])
            if m is None:
                rows.append({"covariance": cov, "n": n, "failed": True})
                continue
            ll_all, ll_fit = filtered(m, X)[1], filtered(m, X[:n_fit])[1]
            rows.append({"covariance": cov, "n": n, "failed": False, "train_per_obs": m["loglik"] / n_fit,
                         "heldout_per_obs": (ll_all - ll_fit) / n_out, **diagnostics(m, viterbi(m, X[:n_fit])),
                         "heldout_restarted_per_obs": filtered(m, X[n_fit:])[1] / n_out})
    return rows


def run_stability(X, s) -> list[dict]:
    rows = []
    for n in s["E3"]["stability_n_states"]:
        paths = [viterbi(m, X) for seed in s["E3"]["stability_init_seeds"]
                 if (m := fit(X, n, "full", s["fit"]["sweep_n_iter"], [seed])) is not None]
        pairs = [adjusted_rand_score(a, b) for i, a in enumerate(paths) for b in paths[i + 1:]]
        rows.append({"n": n, "runs": len(paths), "mean_pairwise_ari": float(np.mean(pairs))})
    return rows


def replicate(seed: int) -> dict:
    s = load_sim_settings()
    prices, regimes = make_synthetic(seed)
    F = regime_features(prices)
    truth = regimes.reindex(F.index).to_numpy()
    X = F.to_numpy()
    e3 = s["E3"]
    stab = e3["stability_seeds_first"] <= seed < e3["stability_seeds_first"] + e3["stability_seeds_count"]
    return {"seed": seed, "rows": len(X), "features": X.shape[1], "E1": run_e1(X, truth, s), "E2": run_e2(F, truth, s),
            "E3": run_e3(X, s), "stability": run_stability(X, s) if stab else []}


# ── Summaries ────────────────────────────────────────────────────────────────

def paired_difference(a: np.ndarray, b: np.ndarray, s: dict) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    inf = s["inference"]
    rng = np.random.default_rng(inf["bootstrap_seed"])
    means = d[rng.integers(0, len(d), size=(inf["bootstrap_resamples"], len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - inf["level"]) / 2, 1 - (1 - inf["level"]) / 2])
    return {"mean_difference": d.mean(), "ci_low": lo, "ci_high": hi,
            "wilcoxon_p": float(wilcoxon(d).pvalue), "share_above_zero": float((d > 0).mean())}


def selected(df: pd.DataFrame, column: str, best: str) -> pd.Series:
    """Chosen n for each replication."""
    pick = df.groupby("seed")[column].idxmin() if best == "min" else df.groupby("seed")[column].idxmax()
    return df.loc[pick].set_index("seed")["n"]


def summarise(reps: list[dict], s: dict) -> dict[str, pd.DataFrame]:
    tables = {}
    e1 = pd.DataFrame([{"seed": r["seed"], **x} for r in reps for x in r["E1"]])
    e3 = pd.DataFrame([{"seed": r["seed"], **x} for r in reps for x in r["E3"]])
    grid = s["E1"]["n_states"]
    rows = []
    for cov in s["E1"]["covariances"]:
        a, b = e1[(e1.covariance == cov) & ~e1.failed], e3[(e3.covariance == cov) & ~e3.failed]
        for name, ser in [("Repository BIC", selected(a, "bic_repo", "min")),
                          ("Corrected BIC", selected(a, "bic_corrected", "min")),
                          ("Corrected BIC, start probabilities not counted", selected(a, "bic_corrected_without_start", "min")),
                          ("Held-out likelihood", selected(b, "heldout_per_obs", "max")),
                          ("Held-out likelihood, filter restarted", selected(b, "heldout_restarted_per_obs", "max"))]:
            rows.append({"criterion": name, "covariance": cov, **{f"n = {n}": int((ser == n).sum()) for n in grid},
                         "replications": len(ser), "mean_n": ser.mean()})
    tables["e1_e3_selected_states"] = pd.DataFrame(rows)

    low = s["E1"]["low_occupancy_days"]
    g = e1[~e1.failed].groupby(["covariance", "n"])
    tables["e1_by_states"] = pd.DataFrame({
        "mean_loglik": g.loglik.mean(), "mean_bic_repo": g.bic_repo.mean(), "mean_bic_corrected": g.bic_corrected.mean(),
        "mean_ari": g.ari.mean(), "sd_ari": g.ari.std(), "median_max_condition_number": g.max_condition_number.median(),
        "median_min_state_days": g.min_state_days.median(),
        f"share_with_a_state_under_{low}_days": g.min_state_days.apply(lambda x: (x < low).mean()),
        "share_singular": g.singular.mean(), "share_converged": g.converged.mean(), "fits": g.size()}).reset_index()
    g = e3[~e3.failed].groupby(["covariance", "n"])
    tables["e3_by_states"] = pd.DataFrame({
        "median_train_per_obs": g.train_per_obs.median(), "median_heldout_per_obs": g.heldout_per_obs.median(),
        "median_heldout_restarted_per_obs": g.heldout_restarted_per_obs.median(),
        "median_max_condition_number": g.max_condition_number.median(), "share_singular": g.singular.mean(),
        f"share_with_a_state_under_{low}_days": g.min_state_days.apply(lambda x: (x < low).mean()), "fits": g.size()}).reset_index()

    perf = pd.DataFrame([{"seed": r["seed"], "protocol": p, **v} for r in reps for p, v in r["E2"]["performance"].items()])
    g = perf.groupby("protocol", sort=False)
    tables["e2_protocols"] = pd.DataFrame({
        "mean_sharpe": g.sharpe.mean(), "sharpe_q25": g.sharpe.quantile(.25), "sharpe_q75": g.sharpe.quantile(.75),
        "mean_cagr": g.cagr.mean(), "mean_max_drawdown": g.max_drawdown.mean(), "mean_turnover": g.turnover.mean()}).reset_index()
    wide = perf.pivot(index="seed", columns="protocol", values="sharpe")
    rows = []
    for n in s["E2"]["n_states"]:
        col = lambda p: wide[f"{p}, n = {n}"] if p.startswith("P") else wide[p]
        for a, b in s["inference"]["differences"]:
            rows.append({"n": n, "pair": f"{a} - {b}", **paired_difference(col(a), col(b), s)})
    tables["e2_differences"] = pd.DataFrame(rows)

    rows, conf, ari = [], [], []
    for n in map(str, s["E2"]["n_states"]):
        det = [r["E2"]["detail"][n] for r in reps]
        for kind in ("smoothed", "filtered"):
            for g_ in REGIMES:
                v = pd.DataFrame([d[f"recovery_{kind}"][g_] for d in det])
                rows.append({"n": int(n), "states": kind, "regime": g_, **v.mean().to_dict(), "never_identified": float((v.f1 == 0).mean())})
            c = np.sum([d[f"confusion_{kind}"] for d in det], axis=0)
            for i, g_ in enumerate(REGIMES):
                conf.append({"n": int(n), "states": kind, "true_regime": g_, **{f"called_{h}": c[i, j] / c[i].sum() for j, h in enumerate(REGIMES)}})
        refits = pd.DataFrame([x for d in det for x in d["refits"]])
        ari.append({"n": int(n), **{k: float(np.mean([d[k] for d in det])) for k in
                                    ("ari_smoothed_eval", "ari_filtered_eval", "ari_walkforward_labels_eval")},
                    "median_condition_number_full_sample": float(np.median([d["max_condition_number"] for d in det])),
                    "median_condition_number_refits": refits.max_condition_number.median(),
                    f"share_of_refits_with_a_state_under_{low}_days": float((refits.min_state_days < low).mean()),
                    "share_of_refits_singular": float(refits.singular.mean()),
                    "share_of_refits_converged": float(refits.converged.mean()), "refits": len(refits)})
    tables["e2_recovery_by_regime"] = pd.DataFrame(rows)
    tables["e2_confusion"] = pd.DataFrame(conf)
    tables["e2_fit_checks"] = pd.DataFrame(ari)
    st = pd.DataFrame([x for r in reps for x in r["stability"]])
    if len(st):
        tables["e3_stability"] = st.groupby("n").agg(mean_pairwise_ari=("mean_pairwise_ari", "mean"), series=("runs", "size")).reset_index()
    return tables


NOTES = {"e2_protocols": "Evaluation rows 756 onward (1060 days); benchmark: buy and hold; after costs of 10 bps per unit of equity-weight change.",
         "e2_differences": "Sharpe-ratio differences, after costs of 10 bps; paired across replications; intervals cover noise draws only."}


def load_or_run(seeds: list[int], refit: bool, workers: int) -> list[dict]:
    path = OUT / "sim_replications.json"
    done = {}
    if path.exists() and not refit:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["settings_hash"] == settings_hash():
            done = {r["seed"]: r for r in cached["replications"]}
    todo = [x for x in seeds if x not in done]
    failed = {}
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(replicate, x): x for x in todo}
            for f in as_completed(jobs):
                try:
                    done[jobs[f]] = f.result()
                except Exception as e:                      # keep the others; reported below
                    failed[jobs[f]] = repr(e)
                    print(f"  replication {jobs[f]} FAILED: {e!r}", flush=True)
                    continue
                print(f"  replication {jobs[f]} done ({len(done)}/{len(seeds)})", flush=True)
                OUT.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"synthetic": True, "settings_hash": settings_hash(),
                                            "replications": [done[k] for k in sorted(done)]}), encoding="utf-8")
    if failed:
        raise RuntimeError(f"{len(failed)} replications failed; the rest are cached: {failed}")
    if todo:
        append_log("configuration run", "Simulation study E1-E3 (synthetic data)",
                   f"Simulation settings (hash {settings_hash()}). {len(todo)} replications computed. Synthetic data only.",
                   "regime_eval/simulation.py", "Tables in results/synthetic/")
    return [done[x] for x in seeds]


def main(refit: bool = False, workers: int | None = None) -> dict[str, pd.DataFrame]:
    s = load_sim_settings()
    seeds = list(range(s["data"]["seeds_first"], s["data"]["seeds_first"] + s["data"]["seeds_count"]))
    reps = load_or_run(seeds, refit, workers or max(1, (os.cpu_count() or 2) // 2))
    tables = summarise(reps, s)
    OUT.mkdir(parents=True, exist_ok=True)
    print("SYNTHETIC DATA. These figures describe a simulated series, not any market.")
    for name, t in tables.items():
        with open(OUT / f"sim_{name}.csv", "w", encoding="utf-8", newline="") as f:
            f.write(HEADER.format(seeds=f"{seeds[0]}-{seeds[-1]}", note=NOTES.get(name, "")))
            t.to_csv(f, index=False, float_format="%.6g", lineterminator="\n")
        print(f"\n[{name}]\n{t.round(3).to_string(index=False)}")
    return tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    main(a.refit, a.workers)
