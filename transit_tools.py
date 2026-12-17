# Functions shared by the numbered scripts: reading the data, the transit model, and the fits
import csv
import numpy as np
from scipy.optimize import brentq, curve_fit, least_squares
from config import T0, PERIOD, P_HOURS, TESS_WINDOW_H, TESS_BASE_H, GAIA_FILE, SIGMA_LOW, DIP_WINDOW_H, RESULTS_DIR, MIN_SHAPE


# ---------------- data ----------------

def tcb_to_tdb(jd_tcb):
    # Gaia times are in Barycentric Coordinate Time (TCB); the ephemeris is in Barycentric Dynamical Time (TDB)
    # TDB runs slower at a fixed rate (IAU 2006 Resolution B3): about 20 s different in 2017
    return jd_tcb - 1.550519768e-8 * (jd_tcb - 2443144.5003725) - 6.55e-5 / 86400


def read_gaia_g(csv_file):
    # Gaia DR4 epoch photometry, G band: time (BJD_TDB), flux and flux error (electrons/s)
    with open(csv_file, newline="") as fh:
        rows = list(csv.DictReader(fh))
    num = lambda col: np.array([float(r[col]) if r[col] != "" else np.nan for r in rows])
    # g_obs_time is BJD_TCB - 2455197.5
    t = tcb_to_tdb(num("g_obs_time") + 2455197.5)
    f, e = num("g_flux"), num("g_flux_error")
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e)
    return t[ok], f[ok], e[ok]


def read_tess_qlp(fits_file):
    # TESS Quick-Look Pipeline (QLP) light curve: time (BJD_TDB) and simple-aperture flux normalized to its median
    from astropy.io import fits
    d = fits.getdata(fits_file, 1)
    # quality 0 = good; 2048 flags stray light that QLP has already corrected
    ok = np.isin(d["QUALITY"], (0, 2048)) & np.isfinite(d["SAP_FLUX"]) & np.isfinite(d["TIME"])
    t = np.asarray(d["TIME"][ok], dtype=float) + 2457000.0
    y = np.asarray(d["SAP_FLUX"][ok], dtype=float)
    return t, y / np.median(y)


def phase_of(t):
    # orbital phase from -0.5 to 0.5, zero at the ephemeris minimum
    return ((t - T0) / PERIOD + 0.5) % 1 - 0.5


def robust_sigma(x):
    # scatter estimated from the median absolute deviation
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def load_gaia():
    # Gaia G band as used throughout: flux normalized to its median, one-sided outlier clip, and the baseline exposures
    # returns time, flux, error, baseline mask (True = outside the transit window), number of exposures removed
    t, f, e = read_gaia_g(GAIA_FILE)
    med = np.median(f)
    f, e = f / med, e / med
    keep = f >= np.median(f) - SIGMA_LOW * robust_sigma(f)
    t, f, e = t[keep], f[keep], e[keep]
    # hours from the nearest minimum; the window reaches past half an orbit, so test the next minimum as well
    h = phase_of(t) * P_HOURS
    lo, hi = DIP_WINDOW_H
    in_dip = ((h > lo) & (h < hi)) | ((h + P_HOURS > lo) & (h + P_HOURS < hi))
    return t, f, e, ~in_dip, int((~keep).sum())


def load_tess_table():
    # per-transit TESS fits from step 2: orbit, depth, depth error, and shape rows (phase_min, w_in, w_out)
    with open(RESULTS_DIR / "tess_transits.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    col = lambda c: np.array([float(r[c]) for r in rows])
    shapes = np.stack([col("phase_min"), col("w_in"), col("w_out")], axis=1)
    return dict(sector=col("sector").astype(int), orbit=col("orbit").astype(int), depth=col("depth"), depth_err=col("depth_err"), shapes=shapes)


# ---------------- transit model ----------------

def ahs_shape(d, w_in, w_out):
    # asymmetric hyperbolic secant (AHS; Rappaport et al. 2014) of unit depth, for ONE orbit
    # d: phase offset from the deepest point; w_in, w_out: ingress and egress e-folding timescales (in phase)
    # x_peak shifts the AHS so that its deepest point is at d = 0, and norm makes that depth exactly 1
    x_peak = w_in * w_out / (w_in + w_out) * np.log(w_out / w_in)
    norm = np.exp(-x_peak / w_in) + np.exp(x_peak / w_out)
    a = np.clip(-(d + x_peak) / w_in, -700, 700)
    b = np.clip((d + x_peak) / w_out, -700, 700)
    return norm / (np.exp(a) + np.exp(b))


def ahs_model(phase, depth, phase_min, w_in, w_out, baseline):
    # periodic AHS transit against phase; the neighboring orbits are included so the long egress wraps around
    d = (np.asarray(phase, dtype=float) - phase_min + 0.5) % 1 - 0.5
    return baseline - depth * sum(ahs_shape(d + k, w_in, w_out) for k in (-1, 0, 1))


def unit_dip_at(t, phase_min, w_in, w_out, period=PERIOD):
    # unit-depth dip at each time and the orbit each time belongs to (orbit 0 holds T0)
    cyc = (t - T0) / period - phase_min
    orbit = np.round(cyc).astype(int)
    return ahs_shape(cyc - orbit, w_in, w_out), orbit


# ---------------- TESS: one transit at a time ----------------

def tess_transits(t, y):
    # cut the light curve into single transits and divide each by a line through its two baseline windows
    # a transit is kept only if both baseline windows are >= 60% covered and the dip (-5 to +20 h) is >= 85% covered
    # returns one dict per transit: orbit number, hours from the ephemeris minimum, relative flux, and point-to-point noise
    step = np.median(np.diff(t)) * 24.0
    out = []
    for n in np.unique(np.round((t - T0) / PERIOD).astype(int)):
        x = (t - T0 - n * PERIOD) * 24.0
        m = (x > TESS_WINDOW_H[0]) & (x < TESS_WINDOW_H[1])
        x, f = x[m], y[m]
        b1 = (x > TESS_BASE_H[0]) & (x < TESS_BASE_H[1])
        b2 = (x > TESS_BASE_H[0] + P_HOURS) & (x < TESS_BASE_H[1] + P_HOURS)
        need = [(TESS_BASE_H, 0.6), ((TESS_BASE_H[0] + P_HOURS, TESS_BASE_H[1] + P_HOURS), 0.6), ((-5.0, 20.0), 0.85)]
        if any(((x > lo) & (x < hi)).sum() * step < frac * (hi - lo) for (lo, hi), frac in need):
            continue
        # linear baseline between the medians of the two windows (centered at -7 h and -7 h + one period)
        y1, y2 = np.median(f[b1]), np.median(f[b2])
        rel = f / (y1 + (y2 - y1) * (x - np.mean(TESS_BASE_H)) / P_HOURS)
        noise = np.std(np.r_[rel[b1] - np.median(rel[b1]), rel[b2] - np.median(rel[b2])])
        out.append(dict(orbit=int(n), hours=x, flux=rel, noise=noise, cadence_h=step))
    return out


def fit_tess_transit(tr):
    # AHS fit to one TESS transit; free: depth, time of minimum (h), ingress and egress (phase), baseline
    model = lambda x, depth, x0, w_in, w_out, base: base - depth * ahs_shape((x - x0) / P_HOURS, w_in, w_out)
    x, f = tr["hours"], tr["flux"]
    p0 = [1 - f[(x > -1) & (x < 1.5)].min(), 0.0, 0.02, 0.12, 1.0]
    bounds = ([0, -3, 1e-3, 1e-3, 0.99], [0.05, 3, 0.2, 0.8, 1.01])
    p, cov = curve_fit(model, x, f, p0=p0, sigma=np.full(len(f), tr["noise"]), absolute_sigma=True, bounds=bounds)
    return p, np.sqrt(np.diag(cov))


# ---------------- Gaia: depth of each orbit with the shape held fixed ----------------

def jitter_for_unit_chi2(r, e, dof):
    # extra noise, added in quadrature to every error, that makes the residuals r have reduced chi-square 1
    excess = lambda j: np.sum(r**2 / (e**2 + j**2)) - dof
    return brentq(excess, 0.0, 10 * np.std(r) + 1e-6) if excess(0.0) > 0 else 0.0


def depths_one_shape(t, f, e, shape, base_mask):
    # baseline and jitter from the baseline exposures, then a least-squares depth for every orbit holding an exposure
    # shape = (phase_min, w_in, w_out); base_mask = True for exposures outside the transit window
    # returns {orbit: (depth, error, largest unit-depth dip sampled, number of exposures)}, baseline, jitter
    s, orbit = unit_dip_at(t, *shape)
    fb, eb = f[base_mask], e[base_mask]
    # baseline and jitter depend on each other, so iterate
    jitter = 0.0
    for _ in range(8):
        wb = 1 / (eb**2 + jitter**2)
        base = np.sum(wb * fb) / np.sum(wb)
        jitter = jitter_for_unit_chi2(fb - base, eb, len(fb) - 1)
    wb = 1 / (eb**2 + jitter**2)
    base, base_err = np.sum(wb * fb) / np.sum(wb), 1 / np.sqrt(np.sum(wb))
    w = 1 / (e**2 + jitter**2)
    res = {}
    for n in np.unique(orbit):
        m = orbit == n
        norm = np.sum(w[m] * s[m]**2)
        if norm == 0:
            continue
        # the model is linear in the depth: flux = base - depth * s
        depth = np.sum(w[m] * s[m] * (base - f[m])) / norm
        # statistical error plus the effect of the baseline uncertainty
        err = np.hypot(1 / np.sqrt(norm), base_err * np.sum(w[m] * s[m]) / norm)
        res[int(n)] = (depth, err, s[m].max(), int(m.sum()))
    return res, base, jitter


def orbit_depths(t, f, e, shapes, base_mask):
    # depth of every orbit for a set of transit shapes (rows of phase_min, w_in, w_out)
    # value and statistical error use the median shape; the shape error is the robust spread over all shapes
    med = np.median(shapes, axis=0)
    central, base, jitter = depths_one_shape(t, f, e, med, base_mask)
    every = [depths_one_shape(t, f, e, sh, base_mask)[0] for sh in shapes]
    rows = []
    for n, (depth, err, smax, npts) in central.items():
        shape_err = robust_sigma(np.array([a[n][0] for a in every if n in a]))
        rows.append((n, T0 + (n + med[0]) * PERIOD, depth, np.hypot(err, shape_err), err, shape_err, npts, smax))
    cols = ("orbit", "t_min", "depth", "depth_err", "depth_err_stat", "depth_err_shape", "n_points", "max_shape")
    return {c: np.array([r[k] for r in rows]) for k, c in enumerate(cols)}, med, base, jitter


def weighted_mean(x, err):
    w = 1 / err**2
    return np.sum(w * x) / np.sum(w), 1 / np.sqrt(np.sum(w))


# ---------------- Gaia: one transit fitted to the folded data ----------------

def fit_folded(phase, f, e, prior_mean, prior_sig, n_iter=6):
    # one AHS fitted to all folded exposures: depth, phase_min, w_in, w_out, baseline
    # the three shape parameters have Gaussian priors (from TESS); the jitter is set so the reduced chi-square is 1
    lower, upper = np.array([0, -0.2, 1e-3, 1e-3, 0.9]), np.array([0.2, 0.2, 0.5, 0.5, 1.1])
    start = np.r_[max(1 - f.min(), 1e-4), np.clip(prior_mean, lower[1:4], upper[1:4]), 1.0]
    # with the priors, the shape is mostly set by TESS, so only depth and baseline count as free parameters
    dof = len(f) - 2

    def residuals(p, jitter):
        r = (f - ahs_model(phase, *p)) / np.sqrt(e**2 + jitter**2)
        return np.r_[r, (p[1:4] - prior_mean) / prior_sig]

    fit = lambda p, j: least_squares(residuals, p, bounds=(lower, upper), args=(j,), x_scale=[0.01, 0.01, 0.01, 0.05, 0.001])
    jitter, p = 0.0, start
    for _ in range(n_iter):
        p = fit(p, jitter).x
        jitter = jitter_for_unit_chi2(f - ahs_model(phase, *p), e, dof)
    res = fit(p, jitter)
    cov = np.linalg.inv(res.jac.T @ res.jac)
    chi2 = float(np.sum((f - ahs_model(phase, *res.x))**2 / (e**2 + jitter**2)))
    return res.x, cov, jitter, chi2, dof


def chi2_fixed_shape(t, f, sig, shape, period=PERIOD):
    # chi-square of the best transit with a fixed shape (depth and baseline solved linearly) at a trial period
    cyc = (t - T0) / period - shape[0]
    s = sum(ahs_shape(cyc - np.round(cyc) - k, shape[1], shape[2]) for k in (-1, 0, 1))
    A = np.stack([np.ones_like(s), -s], axis=1)
    w = 1 / sig**2
    par = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * f))
    return np.sum(w * (f - A @ par)**2), par[1]


# ---------------- the full Gaia measurement (used on the real data and on every simulated data set) ----------------

def measure_gaia(t, f, e, shapes, base_mask):
    # (1) per-orbit depths with each TESS shape held fixed, and their weighted mean over the well-sampled orbits
    # (2) one AHS fitted to the folded data, shape constrained by Gaussian priors from the TESS shapes
    table, med_shape, base, jitter = orbit_depths(t, f, e, shapes, base_mask)
    # put everything on the baseline level, so the baseline is exactly 1 from here on
    f, e, jitter = f / base, e / base, jitter / base
    for c in ("depth", "depth_err", "depth_err_stat", "depth_err_shape"):
        table[c] = table[c] / base
    good = table["max_shape"] >= MIN_SHAPE
    mean_depth, mean_err = weighted_mean(table["depth"][good], table["depth_err"][good])
    prior_mean, prior_sig = shapes.mean(axis=0), shapes.std(axis=0, ddof=1)
    par, cov, fold_jitter, fold_chi2, fold_dof = fit_folded(phase_of(t), f, e, prior_mean, prior_sig)
    return dict(f=f, e=e, base=base, jitter=jitter, table=table, good=good, med_shape=med_shape,
                mean_depth=mean_depth, mean_err=mean_err, prior_mean=prior_mean, prior_sig=prior_sig,
                fold_par=par, fold_cov=cov, fold_jitter=fold_jitter, fold_chi2=fold_chi2, fold_dof=fold_dof)


# ---------------- memory between transits ----------------

def structure_function(orbit, x, err, kind, edges, n_boot=500, seed=1):
    # for every pair of depths: lag = difference in orbit number; value = squared difference minus both error variances
    # (so pure measurement noise averages to zero). Pairs are grouped by instrument ("TESS-TESS", "Gaia-TESS", ...)
    # returns {pair type: rows of (mean log10 lag, mean value, bootstrap error, number of pairs)} per lag bin
    n = len(x)
    lag = np.abs(orbit[:, None] - orbit[None, :])
    val = (x[:, None] - x[None, :])**2 - err[:, None]**2 - err[None, :]**2
    ptype = np.array([["-".join(sorted((kind[i], kind[j]))) for j in range(n)] for i in range(n)])
    which = np.digitize(lag, edges) - 1
    types = sorted(set(ptype[np.triu_indices(n, 1)]))

    def binned(idx):
        ii, jj = np.triu_indices(len(idx), 1)
        a, b = idx[ii], idx[jj]
        a, b = a[a != b], b[a != b]
        out = {}
        for tp in types:
            for k in range(len(edges) - 1):
                m = (ptype[a, b] == tp) & (which[a, b] == k)
                out[(tp, k)] = (np.mean(np.log10(lag[a, b][m])), np.mean(val[a, b][m]), m.sum()) if m.sum() else (np.nan, np.nan, 0)
        return out

    full = binned(np.arange(n))
    rng = np.random.default_rng(seed)
    boots = [binned(rng.integers(n, size=n)) for _ in range(n_boot)]
    result = {}
    for tp in types:
        rows = [(*full[(tp, k)][:2], np.nanstd([bt[(tp, k)][1] for bt in boots]), full[(tp, k)][2])
                for k in range(len(edges) - 1) if full[(tp, k)][2] >= 3]
        result[tp] = np.array(rows).reshape(-1, 4)
    return result
