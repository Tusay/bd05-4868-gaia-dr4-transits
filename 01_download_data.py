# Step 1: download the input data into data/ (copies are already in the repository; this re-fetches them)
#   Gaia DR4 epoch photometry of BD+05 4868 A from the Gaia Archive (ESA)
#   TESS Quick-Look Pipeline light curves, sectors 55 and 82, from MAST (Mikulski Archive for Space Telescopes)
import sys
import time
import urllib.request
from config import GAIA_ID, TIC_ID, GAIA_FILE, TESS_FILES, DATA_DIR


def fetch(url, out_file, expect):
    # download url to out_file; expect = first bytes of a valid file (the archives answer errors with a web page)
    with urllib.request.urlopen(url, timeout=300) as r:
        data = r.read()
    if not data.startswith(expect):
        raise RuntimeError("%s did not return the expected file. First 200 bytes:\n%s" % (url, data[:200]))
    out_file.write_bytes(data)
    print("saved %s (%d kB)" % (out_file.name, len(data) // 1024))


def qlp_url(sector, tic):
    # QLP high-level science products are filed by sector and by the 16-digit TIC number split into groups of four
    tic16 = "%016d" % tic
    path = "/".join(tic16[i:i + 4] for i in range(0, 16, 4))
    return "https://archive.stsci.edu/hlsps/qlp/s%04d/%s/hlsp_qlp_tess_ffi_s%04d-%s_tess_v01_llc.fits" % (sector, path, sector, tic16)


t_start = time.time()
DATA_DIR.mkdir(exist_ok=True)
# pass --force to overwrite files that are already there
force = "--force" in sys.argv
if force or not GAIA_FILE.exists():
    fetch("https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&ID=Gaia+DR4+%d&FORMAT=CSV" % GAIA_ID,
          GAIA_FILE, b"solution_id")
for sector, out_file in TESS_FILES.items():
    if force or not out_file.exists():
        fetch(qlp_url(sector, TIC_ID), out_file, b"SIMPLE")
print("run time: %.1f s" % (time.time() - t_start))
