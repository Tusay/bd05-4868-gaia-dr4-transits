# Transits of the disintegrating planet BD+05 4868 Ab in Gaia DR4

Code and data for the AAS Research Note *The Disintegrating Planet BD+05 4868 Ab Before Its Discovery: Transits in Gaia DR4* (Tusay, Tzanidakis & Davenport).

BD+05 4868 Ab ([Hon et al. 2025](https://ui.adsabs.harvard.edu/abs/2025ApJ...984L...3H)) is a disintegrating rocky planet whose dusty, asymmetric transits were discovered in TESS photometry from 2022 and 2024. Gaia Data Release 4 (DR4) contains 76 *G*-band measurements of the star from 2014 to 2019. This code recovers the transits in those measurements, measures their depth, and compares it with the TESS-era depth after resampling TESS the way Gaia observed.

## Method in brief

1. **TESS transit shapes.** An asymmetric hyperbolic secant (AHS; Rappaport et al. 2014) is fitted to each of the 22 well-covered transits in the TESS Quick-Look Pipeline (QLP) light curves of sectors 55 and 82.
2. **Gaia baseline and noise.** The out-of-transit level is set from Gaia exposures outside the window from 5 h before to 16 h after the time of minimum. Those exposures scatter more than their quoted errors, so a jitter term is added in quadrature until their reduced chi-square is 1.
3. **Gaia depths**, two ways:
   - *per orbit*: with each TESS shape held fixed, a depth is solved for every orbit containing a Gaia exposure. Orbits sampled where the transit is at least 30% of its full depth are averaged.
   - *folded*: one AHS is fitted to all folded exposures, with the shape constrained by Gaussian priors from the 22 TESS shapes.
4. **TESS seen the Gaia way.** 600 synthetic Gaia data sets are built from the TESS photometry at the Gaia exposure times, with Gaia-sized noise, and measured exactly like the real data. This gives the depth Gaia would have reported had the transits been as deep as in TESS.
5. **Depth correlation.** A structure function of the depths and the correlation between consecutive TESS transits test for memory in the dust production.

The ephemeris is that of Hon et al. (2025): P = 1.271869 d, T0 = BJD_TDB 2460556.2892 (time of minimum flux). Gaia times are converted from TCB (Barycentric Coordinate Time) to TDB (Barycentric Dynamical Time).

## Files

| File | What it does |
|---|---|
| `config.py` | Target IDs, ephemeris, file paths and analysis settings, all in one place |
| `transit_tools.py` | Shared functions: data readers, AHS model, depth fits, folded fit, structure function |
| `01_download_data.py` | Re-downloads the inputs (copies are already in `data/`) |
| `02_fit_tess.py` | Fits each TESS transit → `results/tess_transits.csv` |
| `03_fit_gaia.py` | Gaia baseline, jitter, per-orbit and folded depths, detection significance, period check → `results/gaia_orbit_depths.csv`, `results/gaia_results.json` |
| `04_tess_through_gaia.py` | The TESS-through-Gaia simulation → `results/tess_through_gaia.json` |
| `05_depth_correlation.py` | Structure function and lag-one correlation → `results/depth_correlation.png` |
| `06_make_figure.py` | Figure 1 of the note → `results/figure1.pdf` |
| `run_all.py` | Runs steps 2–6 in order |

`data/` holds the Gaia DR4 epoch photometry of BD+05 4868 A (source_id 2700378125204437760) and the QLP light curves of TIC 466376085 for sectors 55 and 82.

## Running it

```bash
pip install -r requirements.txt
python run_all.py          # about a minute; most of it is step 4
```

Each script can also be run on its own, in numerical order. Every script prints the numbers quoted in the note and its run time.

## Requirements

Python 3.9+, NumPy, SciPy, Matplotlib, and Astropy (only to read the TESS FITS files).

## Citation

If you use this code, please cite the research note (reference to be added on publication).

## Acknowledgments

This work uses data from the European Space Agency (ESA) mission Gaia, processed by the Gaia Data Processing and Analysis Consortium (DPAC), and from the TESS mission, obtained from the Mikulski Archive for Space Telescopes (MAST). The code was written with the assistance of Claude (Anthropic) and reviewed by the authors.
