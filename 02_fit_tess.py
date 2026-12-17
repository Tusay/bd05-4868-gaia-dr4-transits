# Step 2: fit an AHS transit to every well-covered TESS transit
# The 22 fitted shapes are later held fixed (Gaia per-orbit depths) or used as priors (Gaia folded fit)
# Writes results/tess_transits.csv (one row per transit) and results/tess_transits.npz (detrended photometry, for step 4)
import csv
import time
import numpy as np
from config import TESS_FILES, RESULTS_DIR, T0, PERIOD, P_HOURS
from transit_tools import read_tess_qlp, tess_transits, fit_tess_transit

t_start = time.time()
RESULTS_DIR.mkdir(exist_ok=True)
rows, saved = [], {}
for sector, fits_file in TESS_FILES.items():
    t, y = read_tess_qlp(fits_file)
    transits = tess_transits(t, y)
    for tr in transits:
        (depth, x0, w_in, w_out, base), err = fit_tess_transit(tr)
        # time of minimum as a phase offset from the ephemeris, so it matches the Gaia shape parameters
        rows.append(dict(sector=sector, orbit=tr["orbit"], t_min_bjd_tdb=T0 + tr["orbit"] * PERIOD + x0 / 24, t_min_err_d=err[1] / 24,
                         depth=depth, depth_err=err[0], phase_min=x0 / P_HOURS, w_in=w_in, w_out=w_out))
        saved["s%d_o%d_hours" % (sector, tr["orbit"])] = tr["hours"]
        saved["s%d_o%d_flux" % (sector, tr["orbit"])] = tr["flux"]
    print("sector %d: cadence %.1f min, %d transits fitted" % (sector, transits[0]["cadence_h"] * 60, len(transits)))

with open(RESULTS_DIR / "tess_transits.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    for r in rows:
        wr.writerow({k: (v if isinstance(v, (int, np.integer)) else "%.7g" % v) for k, v in r.items()})
np.savez(RESULTS_DIR / "tess_transits.npz", **saved)

depth = np.array([r["depth"] for r in rows])
shape = np.array([(r["phase_min"], r["w_in"], r["w_out"]) for r in rows])
med = np.median(shape, axis=0)
print("depth: %.2f%% to %.2f%%, mean %.2f%%" % (100 * depth.min(), 100 * depth.max(), 100 * depth.mean()))
print("median shape: minimum %+.2f h from the ephemeris, ingress %.2f h, egress %.2f h"
      % (med[0] * P_HOURS, med[1] * P_HOURS, med[2] * P_HOURS))
print("run time: %.1f s" % (time.time() - t_start))
