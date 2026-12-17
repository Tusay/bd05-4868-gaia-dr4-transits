# Step 5: is the transit depth correlated from one orbit to the next, or over years?
#   structure function of the Gaia and TESS depths (each divided by its own instrument's mean)
#   correlation between consecutive TESS transits, with its chance probability from shuffling
# Writes results/depth_correlation.png
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from config import RESULTS_DIR
from transit_tools import load_tess_table, structure_function

t_start = time.time()
tess = load_tess_table()
with open(RESULTS_DIR / "gaia_orbit_depths.csv", newline="") as fh:
    gaia = [r for r in csv.DictReader(fh) if r["well_sampled"] == "1"]
orbit = np.r_[[int(r["orbit"]) for r in gaia], tess["orbit"]]
kind = np.array(["Gaia"] * len(gaia) + ["TESS"] * len(tess["orbit"]))
x = np.r_[[float(r["depth"]) for r in gaia], tess["depth"]]
err = np.r_[[float(r["depth_err"]) for r in gaia], tess["depth_err"]]
for name in ("Gaia", "TESS"):
    m = kind == name
    scale = x[m].mean()
    x[m], err[m] = x[m] / scale, err[m] / scale

# lag bins in factors of two: 1, 2-3, 4-7, ... orbits
sf = structure_function(orbit, x, err, kind, 2.0**np.arange(0, 13))
# level expected at every lag for uncorrelated depths: twice the intrinsic variance of the TESS depths
m = kind == "TESS"
var_real = max(np.var(x[m], ddof=1) - np.mean(err[m]**2), 0.0)
for tp, rows in sf.items():
    for lg, val, e, npair in rows:
        print("%-10s lag ~%5.0f orbits: SF %+.3f +/- %.3f (%d pairs)" % (tp, 10**lg, val, e, npair))
print("uncorrelated level: %.3f" % (2 * var_real))

# consecutive TESS transits
idx = np.flatnonzero(m)
pairs = np.array([(i, j) for i in idx for j in idx if orbit[j] - orbit[i] == 1])
r = np.corrcoef(x[pairs[:, 0]], x[pairs[:, 1]])[0, 1]
rng = np.random.default_rng(1)
r_shuf = np.array([np.corrcoef(x[pairs[:, 0]], rng.permutation(x[pairs[:, 1]]))[0, 1] for _ in range(5000)])
print("consecutive TESS transits: %d pairs, r = %+.2f, chance of |r| this large: %.2f" % (len(pairs), r, np.mean(np.abs(r_shuf) >= abs(r))))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.4))
colors = {"Gaia-Gaia": "0.2", "TESS-TESS": "#E69F00", "Gaia-TESS": "0.6"}
ax1.axhline(2 * var_real, color="0.5", ls="--", lw=1, label="uncorrelated")
ax1.axhline(0, color="0.85", lw=0.6)
for tp, rows in sf.items():
    ax1.errorbar(rows[:, 0], rows[:, 1], yerr=rows[:, 2], fmt="o-", ms=4, lw=1, color=colors[tp], label=tp)
ax1.set_xlabel("log lag (orbits)")
ax1.set_ylabel("structure function")
ax1.legend(fontsize=7, frameon=True, framealpha=1)
ax2.errorbar(x[pairs[:, 0]], x[pairs[:, 1]], xerr=err[pairs[:, 0]], yerr=err[pairs[:, 1]], fmt="o", ms=4, lw=0.8, color="#E69F00")
lim = [x[m].min() - 0.1, x[m].max() + 0.1]
ax2.plot(lim, lim, color="0.7", lw=0.8)
ax2.set_xlabel("depth n / mean")
ax2.set_ylabel("depth n+1 / mean")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "depth_correlation.png", dpi=200)
print("run time: %.1f s" % (time.time() - t_start))
