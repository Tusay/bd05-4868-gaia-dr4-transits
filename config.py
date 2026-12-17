# Settings shared by every script: target identifiers, ephemeris, file locations and analysis choices
from pathlib import Path

# BD+05 4868 A: Gaia DR4 source_id and TESS Input Catalog (TIC) number
GAIA_ID = 2700378125204437760
TIC_ID = 466376085
TESS_SECTORS = (55, 82)

# ephemeris of Hon et al. (2025, ApJL 984, L3), Table 2: period (days) and time of minimum flux (BJD_TDB)
PERIOD = 1.271869
PERIOD_ERR = 0.000001
T0 = 2460556.2892
P_HOURS = PERIOD * 24

# folders: inputs in data/, everything the scripts write in results/
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RESULTS_DIR = HERE / "results"
GAIA_FILE = DATA_DIR / ("gaia_dr4_epoch_photometry_%d.csv" % GAIA_ID)
TESS_FILES = {s: DATA_DIR / ("hlsp_qlp_tess_ffi_s%04d-%016d_tess_v01_llc.fits" % (s, TIC_ID)) for s in TESS_SECTORS}

# TESS: window around each transit (hours from the ephemeris minimum) and the two baseline windows, one orbit apart
TESS_WINDOW_H = (-9.0, -5.0 + P_HOURS)
TESS_BASE_H = (-9.0, -5.0)

# Gaia: one-sided clip of exposures more than this many robust sigma below the median (removes one outlier)
SIGMA_LOW = 12
# hours from minimum during which the star is NOT at its baseline level (from the stacked TESS transits)
DIP_WINDOW_H = (-5.0, 16.0)
# an orbit's depth is "well sampled" if an exposure falls where the unit-depth transit is at least this deep
MIN_SHAPE = 0.3

# TESS-through-Gaia simulation: number of trials, random seed, smoothing of the TESS photometry (hours)
N_TRIALS = 600
SEED = 42
SMOOTH_H = 0.5
