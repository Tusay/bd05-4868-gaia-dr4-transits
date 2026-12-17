# Step 4: what would Gaia have measured if it had observed the TESS-era transits?
# In each trial every Gaia orbit gets one of the 22 TESS transits at random. For each Gaia exposure, the smoothed TESS
# photometry of that transit is read at the same time from minimum, perturbed by a Gaussian draw with that exposure's
# uncertainty (quoted error and jitter in quadrature), and the synthetic data set is measured exactly like the real one.
# Writes results/tess_through_gaia.json
import json
import time
import numpy as np
from config import RESULTS_DIR, N_TRIALS, SEED, SMOOTH_H, P_HOURS, PERIOD, T0
from transit_tools import load_gaia, load_tess_table, measure_gaia, phase_of

t_start = time.time()
t, f, e, base_mask, _ = load_gaia()
tess = load_tess_table()
shapes = tess["shapes"]
gaia = json.load(open(RESULTS_DIR / "gaia_results.json"))
# the simulated data are on the baseline level, so use the baseline-normalized errors and jitter
e = e / gaia["base"]
noise = np.sqrt(e**2 + gaia["jitter"]**2)
observed = (gaia["mean_depth"], gaia["fold_par"][0])

# TESS photometry of each transit, smoothed over SMOOTH_H so TESS's own noise adds little to the Gaia-like noise
npz = np.load(RESULTS_DIR / "tess_transits.npz")
curves = []
for s, o in zip(tess["sector"], tess["orbit"]):
    x, y = npz["s%d_o%d_hours" % (s, o)], npz["s%d_o%d_flux" % (s, o)]
    k = max(int(round(SMOOTH_H / np.median(np.diff(x)))), 1)
    ys = np.convolve(y, np.ones(k) / k, mode="same")
    # drop the edges, where the running mean is incomplete
    curves.append((x[k:-k], ys[k:-k]) if k > 1 else (x, ys))

# each Gaia exposure's time from minimum, inside the TESS window (-9 h to one orbit later)
hours = phase_of(t) * P_HOURS
hours = np.where(hours < -8.5, hours + P_HOURS, hours)
med_shape = np.median(shapes, axis=0)
orbit = np.round((t - T0) / PERIOD - med_shape[0]).astype(int)

rng = np.random.default_rng(SEED)
trials = []
for _ in range(N_TRIALS):
    flux = np.empty(len(t))
    for n in np.unique(orbit):
        m = orbit == n
        x, y = curves[rng.integers(len(curves))]
        flux[m] = np.interp(hours[m], x, y)
    sim = measure_gaia(t, flux + rng.normal(0, noise), e, shapes, base_mask)
    trials.append((sim["mean_depth"], sim["fold_par"][0]))
trials = np.array(trials)

summary = {}
for k, name in enumerate(("per-orbit weighted mean", "folded fit")):
    lo, med, hi = np.percentile(trials[:, k], [16, 50, 84])
    frac = np.mean(trials[:, k] <= observed[k])
    summary[name] = dict(observed=observed[k], median=med, lo=lo, hi=hi, frac_below=frac)
    print("%-24s Gaia %.2f%% | TESS seen by Gaia %.2f%% (+%.2f / -%.2f) | %.1f%% of trials as low | ratio %.2f"
          % (name, 100 * observed[k], 100 * med, 100 * (hi - med), 100 * (med - lo), 100 * frac, observed[k] / med))
json.dump(summary, open(RESULTS_DIR / "tess_through_gaia.json", "w"), indent=1)
print("run time: %.1f s" % (time.time() - t_start))
