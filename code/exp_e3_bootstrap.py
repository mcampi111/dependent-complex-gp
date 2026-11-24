"""Block bootstrap and adjacent-block dependence diagnostics for the ERD of Experiment E3.

Uses the per-block log-likelihood curves saved by exp_e3_erd.py (exp_e3_blocks_<subj>.npz).
For each subject and model ("two": C3 and O; "c3": C3 only):
  * posterior: blocks treated as independent, flat prior on power (as in the paper);
  * iid bootstrap: resample blocks with replacement within condition and run;
  * moving-block bootstrap: resample runs of L consecutive blocks (onset order, within run),
    keeping their labels, which preserves short-range dependence between adjacent blocks;
  * dependence diagnostic: lag-1 correlation of the per-block MLE log-power residual
    (block MLE minus its condition mean within run), along onset order within runs,
    with a permutation p-value.
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
SUBJECTS = [f"S{i:03d}" for i in range(1, 11)]
NB = int(__import__("os").environ.get("NB", 2000))
L = 3


def grid_post(ll_sum, grid):
    lp = ll_sum + grid
    w = np.exp(lp - lp.max())
    return w / w.sum()


def median_s(w, grid):
    c = np.cumsum(w)
    return grid[np.searchsorted(c, 0.5)]


def erd_point(ll, cls, grid, idx):
    s = {}
    for c in ("T0", "T2"):
        ii = idx[cls[idx] == c]
        s[c] = median_s(grid_post(ll[ii].sum(0), grid), grid)
    return np.exp(s["T2"] - s["T0"]) - 1


def erd_post(ll, cls, grid, rng, n=20000):
    w = {c: grid_post(ll[cls == c].sum(0), grid) for c in ("T0", "T2")}
    d = np.exp(rng.choice(grid, n, p=w["T2"]) - rng.choice(grid, n, p=w["T0"])) - 1
    return float(np.median(d)), np.percentile(d, [2.5, 97.5])


def iid_boot(ll, cls, run, grid, rng):
    out = []
    for _ in range(NB):
        idx = []
        for r in np.unique(run):
            for c in ("T0", "T2"):
                ii = np.where((run == r) & (cls == c))[0]
                if len(ii):
                    idx.append(rng.choice(ii, len(ii)))
        out.append(erd_point(ll, cls, grid, np.concatenate(idx)))
    return np.array(out)


def mb_boot(ll, cls, run, onset, grid, rng):
    out = []
    for _ in range(NB):
        idx = []
        for r in np.unique(run):
            ii = np.where(run == r)[0]
            ii = ii[np.argsort(onset[ii])]
            n = len(ii)
            starts = np.arange(n - L + 1)
            take = []
            while len(take) < n:
                s0 = rng.choice(starts)
                take.extend(ii[s0:s0 + L])
            idx.append(np.array(take[:n]))
        idx = np.concatenate(idx)
        if min((cls[idx] == c).sum() for c in ("T0", "T2")) == 0:
            continue
        out.append(erd_point(ll, cls, grid, idx))
    return np.array(out)


def lag1(ll, cls, run, onset, grid, rng, nperm=2000):
    smle = grid[np.argmax(ll, axis=1)]
    res = smle.copy()
    for r in np.unique(run):
        for c in np.unique(cls):
            ii = (run == r) & (cls == c)
            res[ii] = smle[ii] - smle[ii].mean()
    seqs = []
    for r in np.unique(run):
        ii = np.where(run == r)[0]
        seqs.append(res[ii[np.argsort(onset[ii])]])

    def stat(sq):
        a = np.concatenate([x[:-1] for x in sq]); b = np.concatenate([x[1:] for x in sq])
        return float(np.corrcoef(a, b)[0, 1])

    obs = stat(seqs)
    null = [stat([rng.permutation(x) for x in seqs]) for _ in range(nperm)]
    p = float(np.mean(np.abs(null) >= abs(obs)))
    return obs, p


def run():
    rng = np.random.default_rng(5)
    rows = {}
    for subj in SUBJECTS:
        f = OUT / f"exp_e3_blocks_{subj}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        grid, cls, rn, on = z["grid"], z["cls"].astype(str), z["run"], z["onset"]
        rows[subj] = {}
        for name, key in (("two", "ll_two"), ("c3", "ll_c3")):
            ll = z[key]
            est, ci = erd_post(ll, cls, grid, rng)
            bi = iid_boot(ll, cls, rn, grid, rng)
            bm = mb_boot(ll, cls, rn, on, grid, rng)
            r1, p1 = lag1(ll, cls, rn, on, grid, rng)
            rows[subj][name] = dict(
                post_est=est, post_ci=[float(x) for x in ci],
                iid_ci=[float(x) for x in np.percentile(bi, [2.5, 97.5])],
                mb_ci=[float(x) for x in np.percentile(bm, [2.5, 97.5])],
                lag1=r1, lag1_p=p1)
            print(subj, name, rows[subj][name], flush=True)
    summ = {}
    for name in ("two", "c3"):
        R = [rows[s][name] for s in rows]
        w = lambda k: np.array([r[k][1] - r[k][0] for r in R])
        summ[name] = dict(
            n=len(R),
            post_width_med=float(np.median(w("post_ci"))),
            iid_width_med=float(np.median(w("iid_ci"))),
            mb_width_med=float(np.median(w("mb_ci"))),
            ratio_mb_post_med=float(np.median(w("mb_ci") / w("post_ci"))),
            n_post_below0=int(sum(r["post_ci"][1] < 0 for r in R)),
            n_mb_below0=int(sum(r["mb_ci"][1] < 0 for r in R)),
            lag1_med=float(np.median([r["lag1"] for r in R])),
            lag1_range=[float(min(r["lag1"] for r in R)), float(max(r["lag1"] for r in R))],
            n_lag1_p05=int(sum(r["lag1_p"] < 0.05 for r in R)))
    json.dump(dict(per_subject=rows, summary=summ), open(OUT / "exp_e3_bootstrap.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    run()
