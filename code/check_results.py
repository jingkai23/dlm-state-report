"""Recompute question-level estimates and check them against the archived summaries."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def check(name, rows):
    ref = read(name)
    calc = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(
        calc[ref.columns], ref, check_dtype=False, rtol=1e-9, atol=1e-10
    )
    print(f"PASS  {name} ({len(ref)} rows)")


def estimate(values, seed=20261211):
    """The input vector contains one contrast per question."""
    v = np.asarray(values, dtype=float)
    assert v.ndim == 1 and np.isfinite(v).all()
    idx = np.random.default_rng(seed).integers(len(v), size=(10000, len(v)))
    lo, hi = np.quantile(v[idx].mean(axis=1), [.025, .975])
    return dict(avg=v.mean(), low=lo, high=hi)


def replay():
    rows = []
    for model, x in read("replay77").groupby("model"):
        assert len(x) == 77 and x.question.nunique() == 38
        assert not x.duplicated(["question", "position"]).any()
        for control in ["OFF", "SHUFFLE"]:
            # Average within each question before differencing.
            v = x.groupby("question")[["lp_TRUE", "lp_" + control]].mean()
            gain = v.lp_TRUE - v["lp_" + control]
            a, b = x.hit_TRUE, x["hit_" + control]
            rows.append(dict(
                model=model, control=control, true_hits=a.sum(), control_hits=b.sum(),
                wins=(a > b).sum(), losses=(a < b).sum(),
                true_all=a.groupby(x.question).min().sum(),
                control_all=b.groupby(x.question).min().sum(),
                n_improved=(gain > 0).sum(), median=gain.median(), **estimate(gain)
            ))
        changes = x.loc[x.hit_TRUE != x.hit_OFF].sort_values("step")
        recorded = read("case_probabilities").query("model == @model").sort_values("step")
        assert len(changes) == len(recorded) == 2
        for col in ["TRUE", "OFF", "SHUFFLE"]:
            np.testing.assert_allclose(np.exp(changes["lp_" + col]), recorded[col])
        np.testing.assert_array_equal(changes[["step", "gold"]], recorded[["step", "gold"]])
    check("mechanism_digits", rows)


def repeated_digits():
    rows = []
    for panel, x in read("digit_events").groupby("panel", sort=False):
        rates = 1 - x.groupby(["question", "repeat"]).correct.mean().unstack()
        both = rates.dropna()
        result = estimate(both[True] - both[False], 20261214)
        rows.append(dict(panel=panel, n=len(both), err_repeat=both[True].mean(),
                         err_other=both[False].mean(), diff=result["avg"],
                         low=result["low"], high=result["high"]))
    check("digit_within_case", rows)


def online():
    x = read("online256")
    assert x.shape == (256, 5) and x.sum().tolist() == [83, 81, 62, 56, 60]
    x["shuffle_mean"] = x.filter(like="ON-SHUF").mean(axis=1)
    contrasts = [("ON", "OFF"), ("ON", "shuffle_mean"), ("OFF", "shuffle_mean")]
    check("mechanism_online", [dict(lhs=a, rhs=b, **estimate(x[a] - x[b]))
                               for a, b in contrasts])


def holdout():
    # Preserve archived comparison order and its shared random-number stream.
    rng = np.random.default_rng(20261214)
    results = []
    for name, x in read("holdout_outcomes").groupby("comparison", sort=False):
        a, b = x.reference, x.candidate
        n = len(x)
        d = (b - a).to_numpy()
        bs = 100 * d[rng.integers(n, size=(10000, n))].mean(axis=1)
        lo, hi = np.quantile(bs, [.025, .975])
        results.append(dict(comparison=name, n=n, base=a.sum(), other=b.sum(),
                            wins=(d > 0).sum(), losses=(d < 0).sum(),
                            pp=round(100*d.mean(), 3), lo=round(lo, 3), hi=round(hi, 3)))
    check("self_kd_holdout", results)


def branch_changes():
    rows = []
    df = read("branch_events")
    for (name, pair), g in df.groupby(["group", "comparison"], sort=True):
        counts = g.loc[:, "pre":].sum().to_dict()
        assert counts["post"] - counts["pre"] == counts["rescued"] - counts["harmed"]
        rows.append(dict(group=name, comparison=pair, n=len(g), **counts))
    # The summary uses protocol order rather than alphabetical order.
    ref = read("branch_summary")
    out = ref[["group", "comparison"]].merge(pd.DataFrame(rows), validate="1:1")
    assert len(out) == len(rows)
    check("branch_summary", out)


if __name__ == "__main__":
    replay()
    repeated_digits()
    online()
    holdout()
    branch_changes()
