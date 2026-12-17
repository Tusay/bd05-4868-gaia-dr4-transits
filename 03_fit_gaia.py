# Step 3: measure the transits in the Gaia DR4 G-band epoch photometry
#   baseline and jitter from the exposures outside the transit window
#   (1) depth of each orbit with the TESS shapes held fixed; weighted mean of the well-sampled orbits
#   (2) one AHS fitted to all folded exposures, shape constrained by TESS priors
#   detection significance (flat line vs. transit) and the best-fitting period
# Writes results/gaia_orbit_depths.csv and results/gaia_results.json
import csv
import json
import time
import numpy as np
from config import RESULTS_DIR, PERIOD, PERIOD_ERR, P_HOURS, T0
from transit_tools import load_gaia, load_tess_table, measure_gaia, chi2_fixed_shape

t_start = time.time()
t, f, e, base_mask, n_removed = load_gaia()
tess = load_tess_table()
g = measure_gaia(t, f, e, tess["shapes"], base_mask)
f, e, tab, good = g["f"], g["e"], g["table"], g["good"]
print("Gaia G: %d exposures kept (%d outlier removed), %d orbits before T0 at most"
      % (len(t), n_removed, np.ceil((T0 - t.min()) / PERIOD)))
print("phase error from the period uncertainty at the earliest exposure: %.4f" % ((T0 - t.min()) / PERIOD * PERIOD_ERR / PERIOD))

# baseline exposures: how much they scatter compared with their quoted errors
fb, eb = f[base_mask], e[base_mask]
chi2r_base = np.sum((fb - np.sum(fb / eb**2) / np.sum(1 / eb**2))**2 / eb**2) / (len(fb) - 1)
print("baseline: %d exposures, reduced chi2 %.1f with quoted errors; jitter %.3f%%" % (len(fb), chi2r_base, 100 * g["jitter"]))

# (1) per-orbit depths
d, de = tab["depth"][good], tab["depth_err"][good]
chi2_d = np.sum(((d - g["mean_depth"]) / de)**2)
yrs = (tab["t_min"][good] - tab["t_min"][good].mean()) / 365.25
trend = np.polyfit(yrs, d, 1, w=1 / de, cov="unscaled")
print("per-orbit depths: %d well-sampled orbits, %.2f%% to %.2f%%" % (good.sum(), 100 * d.min(), 100 * d.max()))
print("  weighted mean %.2f +/- %.2f%%; reduced chi2 about the mean %.2f for %d dof; trend %+.2f +/- %.2f %% per year"
      % (100 * g["mean_depth"], 100 * g["mean_err"], chi2_d / (good.sum() - 1), good.sum() - 1, 100 * trend[0][0], 100 * np.sqrt(trend[1][0, 0])))

# (2) folded fit
par, err = g["fold_par"], np.sqrt(np.diag(g["fold_cov"]))
print("folded fit: depth %.2f +/- %.2f%%" % (100 * par[0], 100 * err[0]))
for k, name in ((1, "time of minimum (h)"), (2, "ingress (h)"), (3, "egress (h)")):
    print("  %-20s %+.2f +/- %.2f   (TESS prior %+.2f +/- %.2f)"
          % (name, par[k] * P_HOURS, err[k] * P_HOURS, g["prior_mean"][k - 1] * P_HOURS, g["prior_sig"][k - 1] * P_HOURS))

# detection: flat line vs. transit with the median TESS shape (errors include the jitter)
sig = np.sqrt(e**2 + g["jitter"]**2)
chi2_flat = np.sum((f - np.sum(f / sig**2) / np.sum(1 / sig**2))**2 / sig**2)
chi2_tr, _ = chi2_fixed_shape(t, f, sig, g["med_shape"])
n = len(f)
print("flat line: reduced chi2 %.2f; transit: %.2f; delta chi2 = %.0f for one extra parameter (about %.0f sigma)"
      % (chi2_flat / (n - 1), chi2_tr / (n - 2), chi2_flat - chi2_tr, np.sqrt(chi2_flat - chi2_tr)))

# period: scan around the published value with T0 and the shape fixed
dP = np.linspace(-3e-5, 3e-5, 3001)
c2 = np.array([chi2_fixed_shape(t, f, sig, g["med_shape"], PERIOD + x)[0] for x in dP])
ok1 = dP[c2 - c2.min() < 1]
print("period: best %.6f d (1-sigma %.6f to %.6f); published %.6f +/- %.6f d"
      % (PERIOD + dP[c2.argmin()], PERIOD + ok1.min(), PERIOD + ok1.max(), PERIOD, PERIOD_ERR))

# save the per-orbit table and the numbers used by later steps
with open(RESULTS_DIR / "gaia_orbit_depths.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["orbit", "t_min_bjd_tdb", "depth", "depth_err", "depth_err_stat", "depth_err_shape", "n_points", "max_shape", "well_sampled"])
    for k in range(len(tab["orbit"])):
        wr.writerow([int(tab["orbit"][k]), "%.6f" % tab["t_min"][k]] +
                    ["%.6f" % tab[c][k] for c in ("depth", "depth_err", "depth_err_stat", "depth_err_shape")] +
                    [int(tab["n_points"][k]), "%.4f" % tab["max_shape"][k], int(good[k])])
out = dict(base=g["base"], jitter=g["jitter"], mean_depth=g["mean_depth"], mean_err=g["mean_err"],
           fold_par=par.tolist(), fold_cov=g["fold_cov"].tolist(), med_shape=g["med_shape"].tolist(),
           chi2_flat=chi2_flat, chi2_transit=chi2_tr, n_exposures=n)
json.dump(out, open(RESULTS_DIR / "gaia_results.json", "w"), indent=1)
print("run time: %.1f s" % (time.time() - t_start))
