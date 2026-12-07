"""Extract photo features for every PetFinder training image (run once; cached).

    python image_model/extract_features.py [--limit N]

Kept out of the notebooks on purpose: torch MUST be imported before
scikit-learn (which utils imports), or conda's and torch's OpenMP runtimes
clash and Python segfaults. The dashboard must follow the same import order.
"""
import torch  # noqa: F401  (must stay first)

import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import utils  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    n = ap.parse_args().limit
    t = time.time()
    df, emb = utils.build_petfinder_image_features(limit=n, save=n is None)
    print(f"{len(df):,} photos, embeddings {emb.shape}, {time.time() - t:.0f}s")
