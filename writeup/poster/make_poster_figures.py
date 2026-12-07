"""Build the poster figures from saved results. Run from the repo root:
    python writeup/poster/make_poster_figures.py
Every number is read from a results CSV, except the length-of-stay importance
values, which come from length_of_stay/14_feature_importance.ipynb (PROJECT_CONTEXT 6f).
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"; OUT.mkdir(exist_ok=True)

RED, GRAY, LIGHT, INK, INK2 = "#A32638", "#A8A8A8", "#E4E4E4", "#191919", "#555555"
SEG = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3 (all-pairs safe)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": "#BBBBBB",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})


def bar_ends(ax):
    ax.grid(axis="x", color="#EEEEEE"); ax.set_axisbelow(True)


# ---------- Fig 1: test-set results vs. baseline (both tuned models; accuracy vs. macro-F1) ----------
t = pd.read_csv(ROOT / "final_evaluation/results/test_headline_metrics.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, task, title in zip(axes, ["outcome", "length of stay"], ["Outcome (4 classes)", "Length of stay (4 bins)"]):
    d = t[t.task == task].set_index("model")
    for j, (metric, lab) in enumerate([("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]):
        for k, (m, col, name) in enumerate([("Majority baseline", GRAY, "Always guess most common"), ("Random forest (tuned)", RED, "Random forest"),
                                            ("Gradient boosting (tuned)", "#3A3A3A", "Gradient boosting")]):
            x = j * 4 + k
            v, lo, hi = d.loc[m, metric], d.loc[m, metric + "_lo"], d.loc[m, metric + "_hi"]
            ax.bar(x, v, color=col, width=0.85, label=name if j == 0 else None)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, capsize=4, lw=1.2)
            ax.text(x, hi + 0.015, f"{v:.2f}", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.set_xticks([1, 5], ["Accuracy", "Macro-F1\n(every class counts equally)"])
    ax.set_title(title, loc="left", color=INK, fontweight="bold"); ax.set_ylim(0, 0.85)
    ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
axes[0].set_ylabel("Score on 2023–25 test set")
axes[1].legend(frameon=False, loc="upper right", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "fig1_test_results.png"); plt.close(fig)

# ---------- Fig 2: what drives length of stay ----------
imp = pd.Series({"Age": 0.099, "Breed": 0.034, "Species": 0.024, "Has a name": 0.021, "Intake type": 0.015,
                 "Sex & sterilization": 0.012, "Intake condition": 0.008, "Date & time": 0.004,
                 "Found location": 0.003, "Shelter history": 0.002, "Color": 0.001}).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp.index, imp.values, color=[RED if k == "Age" else GRAY for k in imp.index], height=0.65)
for k, v in imp.items():
    ax.text(v + 0.002, k, f"{v:.3f}", va="center", fontsize=13, color=INK)
ax.set_xlabel("Drop in macro-F1 when shuffled\n(random forest, 2022 validation)"); ax.set_xlim(0, 0.115); bar_ends(ax)
ax.set_title("Age matters most for length of stay", loc="left", color=INK, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig2_los_drivers.png"); plt.close(fig)

# ---------- Fig 3: dog breed segments, shown on real (interpretable) axes ----------
b = pd.read_csv(ROOT / "PCA/results/dog_breed_segments.csv")
b["adopt"] = 100 * b.adoption_rate; b["long"] = 100 * b.long_stay_share; b["rto"] = 100 * b.return_to_owner_rate
labels = {0: "Common mixes & herding dogs", 1: "Bully & large guardian breeds", 2: "Small companion breeds & huskies"}
fig, ax = plt.subplots(figsize=(8.5, 6.2))
for s_ in [0, 1, 2]:
    d = b[b.segment == s_]
    ax.scatter(d.adopt, d.long, s=np.clip(d.n_stays / 25, 30, 500), color=SEG[s_], alpha=0.85,
               edgecolor="white", linewidth=1.5, label=labels[s_])
offs = {"Pit Bull": (12, 6), "Labrador Retriever": (12, -4), "German Shepherd": (10, -16), "Shih Tzu": (8, 6),
        "Siberian Husky": (-110, 22), "Boxer": (8, 6), "Yorkshire Terrier": (8, -14), "Australian Cattle Dog": (8, 6),
        "Chihuahua Shorthair": (24, -22), "American Bulldog": (8, 4)}
for name, o in offs.items():
    r = b[b.breed_primary == name]
    if len(r):
        ax.annotate(name.replace(" Shorthair", ""), (r.adopt.iloc[0], r.long.iloc[0]), xytext=o, textcoords="offset points",
                    fontsize=12, color=INK, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8, shrinkA=0, shrinkB=4))
ax.set_xlabel("Adopted (% of stays)"); ax.set_ylabel("Stayed 30+ days (% of stays)")
leg = ax.legend(frameon=False, loc="upper left", fontsize=12)
for h in leg.legend_handles: h.set_sizes([120])
ax.text(0.99, 0.01, "size = number of stays", transform=ax.transAxes, ha="right", fontsize=11, color=INK2)
ax.grid(color="#EEEEEE"); ax.set_axisbelow(True)
ax.set_title("79 dog breeds fall into 3 groups", loc="left", color=INK, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig3_breed_segments.png"); plt.close(fig)

# ---------- Fig 4: do photos help predict adoption speed? ----------
a = pd.read_csv(ROOT / "image_model/results/ablation.csv", index_col=0).qwk
st = pd.read_csv(ROOT / "image_model/results/embedding_stacking_cv.csv", index_col=0).qwk
rows = [("Pet details only", a["metadata"], GRAY), ("+ photo count", a["metadata + count"], GRAY),
        ("+ photo quality & detection", a["+ quality + detection"], GRAY),
        ("+ CNN image features", a["+ CNN"], RED),
        ("+ CNN, ridge-stacked (ours)", st["metadata + count + ridge-stacked embedding"], RED)][::-1]
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.scatter([r[1] for r in rows], [r[0] for r in rows], color=[r[2] for r in rows], s=220, zorder=3, edgecolor="white", linewidth=2)
for n, v, _ in rows:
    ax.text(v + 0.004, n, f"{v:.3f}", va="center", fontsize=14, color=INK, fontweight="bold")
ax.grid(axis="y", color="#F2F2F2")
ax.set_xlim(0.34, 0.42); ax.set_xlabel("QWK, 5-fold cross-validation (higher is better)"); bar_ends(ax)
ax.set_title("The photo itself adds signal; quality scores don't", loc="left", color=INK, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig4_photo_ablation.png"); plt.close(fig)

# ---------- Fig 5: training our own CNN vs. frozen features ----------
f = pd.read_csv(ROOT / "image_model/results/finetune_stacking_cv.csv", index_col=0)
rows = [("Frozen ResNet-18\n(public weights)", f.loc["metadata + count + frozen CNN (03 baseline)"]),
        ("Trained new head\n(frozen backbone)", f.loc["metadata + count + trained-head CNN"]),
        ("Fine-tuned last block\n(layer 4)", f.loc["metadata + count + layer4-fine-tuned CNN (secondary)"]),
        ("Ridge-stacked\nembedding", st.to_frame().join(pd.read_csv(ROOT / "image_model/results/embedding_stacking_cv.csv", index_col=0)[["qwk_lo", "qwk_hi"]]).loc["metadata + count + ridge-stacked embedding"])]
fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(rows))
v = np.array([r[1].qwk for r in rows]); lo = np.array([r[1].qwk_lo for r in rows]); hi = np.array([r[1].qwk_hi for r in rows])
ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK2, capsize=6, lw=1.6, zorder=2)
ax.scatter(x, v, color=[GRAY, RED, RED, RED], s=260, zorder=3, edgecolor="white", linewidth=2)
for xi, vi in zip(x, v):
    ax.text(xi, hi[xi] + 0.004, f"{vi:.3f}", ha="center", fontsize=14, color=INK, fontweight="bold")
ax.axhline(a["metadata + count"], color=INK2, ls="--", lw=1.2)
ax.text(3.45, a["metadata + count"] - 0.003, "no image features", ha="right", va="top", fontsize=12, color=INK2)
ax.set_xticks(x, [r[0] for r in rows], fontsize=12); ax.set_ylim(0.32, 0.44); ax.set_xlim(-0.5, 3.5)
ax.set_ylabel("QWK (5-fold CV, 95% CI)"); ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
ax.set_title("Our training vs. the public model: a tie", loc="left", color=INK, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig5_cnn_training.png"); plt.close(fig)

# ---------- Fig 6: Grad-CAM, what the CNN looks at ----------
im = Image.open(ROOT / "image_model/results/cam_fast_slow.png").convert("RGB")
W = im.width / 8
tile = lambda r, c: im.crop((int(c * W + 17), [39, 298][r], int(c * W + 17 + 229), [262, 521][r]))
picks = {0: [0, 1, 4, 5], 1: [0, 1, 3, 4]}  # skip the scanned document / collage tiles
fig, axs = plt.subplots(2, 4, figsize=(10, 5.6))
for r in (0, 1):
    for j, c in enumerate(picks[r]):
        axs[r, j].imshow(tile(r, c)); axs[r, j].axis("off")
fig.text(0.01, 0.73, "Predicted\nfastest", fontsize=16, fontweight="bold", color=INK, va="center")
fig.text(0.01, 0.27, "Predicted\nslowest", fontsize=16, fontweight="bold", color=INK, va="center")
fig.subplots_adjust(left=0.14, wspace=0.04, hspace=0.06)
fig.savefig(OUT / "fig6_gradcam.png"); plt.close(fig)

# ---------- Fig 0: project overview diagram ----------
fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
def box(x, y, w, h, txt, fc, tc=INK, bold=False, fs=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold" if bold else "normal")
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6))
box(0.1, 2.7, 2.7, 1.5, "Austin Animal Center\n164k dog & cat stays\n2013–2025", LIGHT)
box(0.1, 0.4, 2.7, 1.5, "PetFinder (Kaggle)\n15k listings\n58k photos", LIGHT)
box(3.6, 2.9, 2.4, 1.1, "Intake-time features\nonly (no leakage)", "white")
box(3.6, 0.6, 2.4, 1.1, "Photo quality score,\ndetection, face model", "white")
ax.add_patch(FancyBboxPatch((3.55, 2.85), 2.5, 1.2, boxstyle="round,pad=0.05,rounding_size=0.15", fc="none", ec="#CCCCCC"))
ax.add_patch(FancyBboxPatch((3.55, 0.55), 2.5, 1.2, boxstyle="round,pad=0.05,rounding_size=0.15", fc="none", ec="#CCCCCC"))
for i, t_ in enumerate(["1  Outcome", "2  Length of stay", "3  Breed segments (PCA)"]):
    box(6.75, 3.75 - i * 0.62, 3.2, 0.5, t_, RED, "white", True, 11.5)
box(6.75, 0.9, 3.2, 0.5, "4  Good vs. bad photos", RED, "white", True, 11.5)
box(10.55, 1.5, 1.4, 1.6, "Shelter\ndecision-\nsupport\ntool", INK, "white", True, 12)
arrow(2.85, 3.45, 3.5, 3.45); arrow(2.85, 1.15, 3.5, 1.15)
arrow(6.1, 3.45, 6.7, 3.45); arrow(6.1, 1.15, 6.7, 1.15)
arrow(10.0, 3.0, 10.5, 2.6); arrow(10.0, 1.15, 10.5, 1.9)
ax.text(0.1, 2.25, "Austin split by time: train < 2022 · validate 2022 · test 2023–25 (scored once)", fontsize=11, color=INK2)
fig.savefig(OUT / "fig0_overview.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))

# ---------- Fig 7: good vs. bad photos (our quality score), cover photos without people ----------
import json, sys
sys.path.insert(0, str(ROOT)); import utils
pf = utils.load_petfinder(); dev_, _ = utils.petfinder_holdout_split(pf)
ph = pd.read_parquet(utils.PETFINDER_FEATURES_PATH)
ph["quality"] = utils.photo_quality_score(ph, json.loads((ROOT / "image_model/results/quality_reference.json").read_text()))
c = ph[(ph.photo_num == 1) & ph.PetID.isin(dev_.PetID) & (ph.n_people == 0)].drop_duplicates("md5")
top = c[c.pet_found == 1].nlargest(5, "quality"); bot = c.nsmallest(5, "quality")
def square(path, size=400):
    im = Image.open(path).convert("RGB"); s = min(im.size)
    return im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((size, size))
fig, axs = plt.subplots(2, 5, figsize=(11, 5.2))
for r, d in enumerate([top, bot]):
    for j, (_, row) in enumerate(d.iterrows()):
        axs[r, j].imshow(square(utils.PETFINDER_DIR / "train_images" / f"{row.PetID}-{row.photo_num}.jpg")); axs[r, j].axis("off")
        axs[r, j].set_title(f"score {row.quality:.0f}", fontsize=12, color=INK2)
fig.text(0.01, 0.72, "Top-scored\nphotos", fontsize=16, fontweight="bold", color=RED, va="center")
fig.text(0.01, 0.27, "Bottom-scored\nphotos", fontsize=16, fontweight="bold", color=INK, va="center")
fig.subplots_adjust(left=0.2, wspace=0.05, hspace=0.18)
fig.savefig(OUT / "fig7_good_vs_bad_photos.png"); plt.close(fig)

# ---------- Fig 8: which photo traits go with a pet being left behind? ----------
R_ = ROOT / "image_model/results"
o = pd.read_csv(R_ / "adjusted_odds_ratios.csv").query("outcome == 'not_adopted' and model == 'adjusted'").set_index("term")
fo = pd.read_csv(R_ / "face_adjusted_or.csv").query("outcome == 'not_adopted'").set_index("exposure")
qn = pd.read_csv(R_ / "quality_no_resolution.csv").query("outcome == 'not_adopted' and model.str.startswith('adjusted')").iloc[0]
rows = [("More photos (2× as many)", *o.loc["log_photos", ["OR", "lo", "hi"]]),
        ("Higher photo-quality score", *o.loc["q", ["OR", "lo", "hi"]]),
        ("  … ignoring image resolution", qn.est, qn.lo, qn.hi),
        ("Pet's face clearly visible*", *fo.loc["face prob per SD", ["OR", "lo", "hi"]]),
        ("A person in the photo", *o.loc["person", ["OR", "lo", "hi"]]),
        ("Pet detected in the photo", *o.loc["pet_seen", ["OR", "lo", "hi"]])][::-1]
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, (n, v, lo, hi) in enumerate(rows):
    clear = lo > 1 or hi < 1
    ax.plot([lo, hi], [i, i], color=INK2, lw=2)
    ax.scatter(v, i, s=200, color=RED if clear else GRAY, zorder=3, edgecolor="white", linewidth=2)
ax.axvline(1, color=INK, lw=1.2, ls="--")
ax.set_xscale("log"); ax.set_xlim(0.6, 1.35)
ax.set_xticks([0.7, 0.8, 0.9, 1, 1.1, 1.25], ["0.7", "0.8", "0.9", "1", "1.1", "1.25"]); ax.minorticks_off()
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set_xlabel("Odds of NOT being adopted after 100 days\n(adjusted for the pet's age, breed, health, etc.; 95% CI)")
ax.text(0.62, len(rows) - 0.35, "← less likely to be left behind", fontsize=12, color=INK2)
ax.text(1.33, len(rows) - 0.35, "more likely →", fontsize=12, color=INK2, ha="right")
ax.set_ylim(-0.6, len(rows) - 0.1); ax.grid(axis="x", color="#EEEEEE"); ax.set_axisbelow(True)
ax.set_title("More photos help", loc="left", color=INK, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig8_photo_traits.png"); plt.close(fig)
print("wrote fig7, fig8")
