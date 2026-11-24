"""Monte Carlo standard errors of the coverage figures quoted in the paper (Sections VII-B, VII-C, VII-E)."""
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent / "results"


def se(x):
    x = np.asarray(x, float).ravel(); x = x[np.isfinite(x)]
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), len(x)


out = {}
b = np.load(R / "exp_b_results.npz")
out["B_gp_coverage"] = se(b["gp_cover"])
c = np.load(R / "exp_c_results.npz")
for k in ("0.0", "0.05"):
    out[f"C_kappa{k}"] = {f"{br:.2f}": se(c[f"gp_cover_k{k}"][i]) for i, br in enumerate(c["bratios"])}
rows = json.load(open(R / "exp_e2_rows.json"))
for m in ("two", "single", "twoC3only"):
    for ltr in sorted({r["ltr"] for r in rows}):
        subj = sorted({r["subject"] for r in rows})
        per = [np.mean([r[f"{m}_amp_cov"] for r in rows if r["subject"] == s and r["ltr"] == ltr]) for s in subj]
        out[f"E2_{m}_ltr{ltr}"] = se(per)
json.dump(out, open(R / "mc_standard_errors.json", "w"), indent=1)
print(json.dumps(out, indent=1))
