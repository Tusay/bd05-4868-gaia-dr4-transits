# Step 6: Figure 1 of the research note
#   (a) Gaia G-band light curve with the fitted transit of each well-sampled orbit
#   (b) depth of those orbits, with their weighted mean and its uncertainty
#   (c) folded light curve with each orbit's model
#   (d) one AHS fitted to the folded data (1-sigma band), and the average TESS transit (1-sigma band) for comparison
# Writes results/figure1.pdf
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from config import RESULTS_DIR, PERIOD
from transit_tools import load_gaia, load_tess_table, ahs_shape, ahs_model, phase_of

t_start = time.time()
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
t, f, e, _, _ = load_gaia()
tess = load_tess_table()
gaia = json.load(open(RESULTS_DIR / "gaia_results.json"))
# plot on the baseline level, with Gaia's quoted errors (no jitter)
f, e = f / gaia["base"], e / gaia["base"]
with open(RESULTS_DIR / "gaia_orbit_depths.csv", newline="") as fh:
    rows = [r for r in csv.DictReader(fh) if r["well_sampled"] == "1"]
t_min = np.array([float(r["t_min_bjd_tdb"]) for r in rows])
depth = np.array([float(r["depth"]) for r in rows])
depth_err = np.array([float(r["depth_err"]) for r in rows])
phase_min, w_in, w_out = gaia["med_shape"]
grid = np.linspace(-0.5, 0.5, 1000)

# one color per well-sampled orbit, by time, shared by panels a-c
cmap = plt.get_cmap("plasma")
cnorm = plt.Normalize((t_min - 2457000).min(), (t_min - 2457000).max())
colors = cmap(cnorm(t_min - 2457000))

# Gaia folded fit: 1-sigma band from 500 parameter sets drawn from the fit covariance
par, cov = np.array(gaia["fold_par"]), np.array(gaia["fold_cov"])
draws = np.clip(np.random.default_rng(1).multivariate_normal(par, cov, 500), [0, -0.2, 1e-3, 1e-3, 0.9], [0.2, 0.2, 0.5, 0.5, 1.1])
gaia_lo, gaia_hi = np.percentile([ahs_model(grid, *p) for p in draws], [16, 84], axis=0)

# TESS: mean of the 22 single-transit models, and the uncertainty of that mean (scatter / sqrt(N))
tess_curves = np.array([ahs_model(grid, d, *sh, 1.0) for d, sh in zip(tess["depth"], tess["shapes"])])
tess_mean = tess_curves.mean(axis=0)
tess_err = tess_curves.std(axis=0, ddof=1) / np.sqrt(len(tess_curves))

# layout: a and b share the time axis; c and d sit below with their own phase axis
fig = plt.figure(figsize=(7.1, 6.3))
gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 0.8, 1.7], hspace=0.0, wspace=0.08, left=0.1, right=0.88, top=0.98, bottom=0.08)
ax_a = fig.add_subplot(gs[0, :])
ax_b = fig.add_subplot(gs[1, :], sharex=ax_a)
sub = gs[2, :].subgridspec(2, 2, height_ratios=[0.28, 1], hspace=0.0, wspace=0.06)
ax_c = fig.add_subplot(sub[1, 0])
ax_d = fig.add_subplot(sub[1, 1], sharey=ax_c)

# (a) light curve and the fitted transit of each well-sampled orbit
ax_a.axhline(1, color="0.6", lw=0.6, zorder=1)
seg = np.linspace(-0.5, 1.0, 300)
for tm, d, c in zip(t_min, depth, colors):
    ax_a.plot(tm + seg * PERIOD - 2457000, 1 - d * ahs_shape(seg, w_in, w_out), color=c, lw=1.2, zorder=3)
ax_a.errorbar(t - 2457000, f, yerr=e, fmt="o", ms=2.5, lw=0.7, color="0.15", zorder=2)
ax_a.set_ylabel("relative flux")
plt.setp(ax_a.get_xticklabels(), visible=False)

# (b) per-orbit depths and their weighted mean
ax_b.axhspan(100 * (gaia["mean_depth"] - gaia["mean_err"]), 100 * (gaia["mean_depth"] + gaia["mean_err"]), color="0.5", alpha=0.2, lw=0)
ax_b.axhline(100 * gaia["mean_depth"], color="0.5", lw=0.8)
for tm, d, de, c in zip(t_min, depth, depth_err, colors):
    ax_b.errorbar(tm - 2457000, 100 * d, yerr=100 * de, fmt="o", ms=4, lw=1.0, color=c, mec="0.2", mew=0.4)
ax_b.set_ylabel("depth (%)")
ax_b.set_xlabel("BJD - 2457000")

# (c) folded data with each orbit's model; (d) folded data with the Gaia and TESS average transits
for ax in (ax_c, ax_d):
    ax.errorbar(phase_of(t), f, yerr=e, fmt="o", ms=2.5, lw=0.7, color="0.15", alpha=0.6, zorder=2)
    ax.set_xlabel("phase")
for d, c in zip(depth, colors):
    ax_c.plot(grid, ahs_model(grid, d, phase_min, w_in, w_out, 1.0), color=c, lw=1.1, zorder=3)
ax_c.set_ylabel("relative flux")
ax_d.fill_between(grid, gaia_lo, gaia_hi, color="#009E73", alpha=0.25, lw=0, zorder=3)
ax_d.plot(grid, ahs_model(grid, *par), color="#009E73", lw=1.4, zorder=4, label="Gaia")
ax_d.fill_between(grid, tess_mean - tess_err, tess_mean + tess_err, color="#D55E00", alpha=0.25, lw=0, zorder=3)
ax_d.plot(grid, tess_mean, color="#D55E00", lw=1.2, ls=":", zorder=4, label="TESS")
ax_d.legend(loc="lower right", frameon=True, framealpha=1.0, fontsize=8)
plt.setp(ax_d.get_yticklabels(), visible=False)

for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")):
    ax.text(0.012, 0.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
cax = fig.add_axes([0.895, 0.08, 0.015, 0.90])
fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=cnorm), cax=cax, label="BJD - 2457000")
fig.savefig(RESULTS_DIR / "figure1.pdf")
i = tess_mean.argmin()
print("panel d: Gaia folded depth %.2f%%; TESS average %.2f +/- %.2f%%" % (100 * par[0], 100 * (1 - tess_mean[i]), 100 * tess_err[i]))
print("run time: %.1f s" % (time.time() - t_start))
