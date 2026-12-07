"""Build a blind photo-rating page (good / okay / bad) for validating the photo-quality score.

Run from the repo root:  python image_model/rating/make_rating_sheet.py
Writes:
  image_model/rating/rate_photos.html   self-contained page (photos embedded; keep it local, don't commit)
  image_model/rating/manifest.csv       which photo is which item, and its hidden quality score

Sample: 200 cover photos (one per listing, exact duplicates removed), 20 from each decile of our quality
score so the whole range is covered, then shuffled. Raters never see the score.
The first 50 items are the overlap set a second rater should also do (for inter-rater agreement).
"""
import base64, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); import utils
OUT = Path(__file__).resolve().parent
N_PER_DECILE, OVERLAP, SEED = 20, 50, utils.SEED

ph = pd.read_parquet(utils.PETFINDER_FEATURES_PATH)
ph["quality"] = utils.photo_quality_score(ph, json.loads((ROOT / "image_model/results/quality_reference.json").read_text()))
c = ph[ph.photo_num == 1].drop_duplicates("md5").copy()
c["decile"] = pd.qcut(c.quality, 10, labels=False)
s = c.groupby("decile").sample(N_PER_DECILE, random_state=SEED)
s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
s["item"] = np.arange(1, len(s) + 1); s["overlap_set"] = s.item <= OVERLAP
s[["item", "PetID", "photo_num", "md5", "quality", "decile", "overlap_set"]].to_csv(OUT / "manifest.csv", index=False)

def b64(row):
    im = Image.open(utils.PETFINDER_DIR / "train_images" / f"{row.PetID}-{row.photo_num}.jpg").convert("RGB")
    im.thumbnail((640, 640)); buf = io.BytesIO(); im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

items = [{"item": int(r.item), "pet": r.PetID, "photo": int(r.photo_num), "src": b64(r)} for r in s.itertuples()]
html = (OUT / "rate_template.html").read_text().replace("__ITEMS__", json.dumps(items)).replace("__OVERLAP__", str(OVERLAP))
(OUT / "rate_photos.html").write_text(html)
print(f"wrote {len(items)} items -> {OUT / 'rate_photos.html'} ({(OUT / 'rate_photos.html').stat().st_size / 1e6:.1f} MB)")
