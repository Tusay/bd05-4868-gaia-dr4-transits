# Run steps 2-6 in order (step 1, the download, is only needed to re-fetch the data in data/)
import subprocess
import sys
import time
from pathlib import Path

t_start = time.time()
here = Path(__file__).resolve().parent
for step in ("02_fit_tess", "03_fit_gaia", "04_tess_through_gaia", "05_depth_correlation", "06_make_figure"):
    print("\n==== %s ====" % step, flush=True)
    subprocess.run([sys.executable, step + ".py"], cwd=here, check=True)
print("\ntotal run time: %.1f s" % (time.time() - t_start))
