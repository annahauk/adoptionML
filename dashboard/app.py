"""Shelter decision-support dashboard (Austin Animal Center + PetFinder photo study).

Run from the repo root:

    /opt/homebrew/anaconda3/bin/python dashboard/train_models.py   # once, ~5 min
    /opt/homebrew/anaconda3/bin/python -m streamlit run dashboard/app.py

Pages
  * Intake check   - score one animal at intake: likely outcome, needs-attention
                     rank, long-stay rank, and what similar past animals did.
  * Shelter roster - score every animal currently in care (or an uploaded
                     intake CSV) and sort by who needs attention first.
  * Photo check    - technical quality of a listing photo + what our photo
                     study did and did not find.
  * Insights       - held-out test results and the project's main findings.

Every score comes from models trained on stays before 2023 and checked on
2023-25 intakes they never saw. Scores describe historical patterns
(associations), not causes, and should support staff judgment, not replace it.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils  # noqa: E402

# The pet detector (torch) runs in a separate process: torch and scikit-learn's
# gradient boosting load clashing OpenMP runtimes and crash/hang in one process.
HAS_TORCH = importlib.util.find_spec("torchvision") is not None

MODELS = Path(__file__).resolve().parent / "models"
FIG = ROOT / "writeup" / "poster" / "figures"
RED, GRAY, CHARCOAL = "#A32638", "#A8A8A8", "#3A3A3A"
OUTCOME_COLORS = {"Adoption": "#00b894", "Transfer": "#257de0",
                  "Return to Owner": "#f47230", "Euthanasia": RED}
OUTCOME_LABEL = {"Euthanasia": "At-risk (euthanasia)"}
LONG_STAY = ["1-3 months", "3+ months"]
ATTENTION_TOP, LONGSTAY_TOP = 0.10, 0.20     # flag the top 10% / 20% of intakes
RAW_COLS = ["animal_id", "name", "found_location", "intake_type", "intake_condition",
            "animal_type", "sex_intake", "age_intake", "breed", "color", "intake_dt", "outcome_dt"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
class ModelCompatibilityError(RuntimeError):
    """Saved models cannot be loaded by this NumPy version."""


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    meta = json.loads((MODELS / "meta.json").read_text())
    try:
        pipes = {k: joblib.load(MODELS / f"{k}.joblib")
                 for k in ["outcome_rf", "outcome_gb", "los_rf", "los_gb"]}
    except ValueError as exc:
        if "is not a known BitGenerator module" not in str(exc):
            raise
        raise ModelCompatibilityError(
            "The saved models were created with a different NumPy version. "
            "Run the dashboard with the same Python environment used to train the models. "
            "For this project, use `/opt/homebrew/anaconda3/bin/python -m streamlit run "
            "dashboard/app.py`."
        ) from exc
    return pipes, meta


@st.cache_data(show_spinner="Loading shelter records…")
def load_episodes() -> pd.DataFrame:
    return utils.load_austin_episodes()


def detect_pets(images: list) -> list[dict] | None:
    """Detection features for each PIL image, computed by dashboard/detect_pet.py."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, img in enumerate(images):
            paths.append(str(Path(d) / f"{i}.png"))
            img.save(paths[-1])
        r = subprocess.run([sys.executable, str(Path(__file__).with_name("detect_pet.py")), *paths],
                           capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        st.warning("Pet detection failed; showing the technical checks only.")
        return None
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def percentile(scores, ref: list[float]) -> np.ndarray:
    """Share of 2023-25 test intakes with a lower score (0-100)."""
    q = np.asarray(ref)
    s = np.atleast_1d(scores)
    return 100 * (np.searchsorted(q, s, "left") + np.searchsorted(q, s, "right")) / (2 * len(q))


def screen_row(meta: dict, name: str, top: float) -> dict:
    return next(r for r in meta["screening"][name]["rows"] if abs(r["top"] - top) < 1e-9)


def score(feats: pd.DataFrame, pipes: dict, meta: dict) -> pd.DataFrame:
    """Model outputs for each row of an intake-feature frame."""
    X = feats[utils.FEATURES]
    p_out = pd.DataFrame(pipes["outcome_gb"].predict_proba(X), columns=pipes["outcome_gb"].classes_, index=feats.index)
    p_los = pd.DataFrame(pipes["los_gb"].predict_proba(X), columns=pipes["los_gb"].classes_, index=feats.index)
    risk = pipes["outcome_rf"].predict_proba(X)[:, list(pipes["outcome_rf"].classes_).index("Euthanasia")]
    rf_los = pipes["los_rf"].predict_proba(X)
    long = rf_los[:, [list(pipes["los_rf"].classes_).index(c) for c in LONG_STAY]].sum(1)
    out = pd.DataFrame(index=feats.index)
    for c in utils.OUTCOME_CLASSES:
        out[f"p_{c}"] = p_out[c]
    out["likely_outcome"] = p_out[utils.OUTCOME_CLASSES].idxmax(axis=1)
    out["likely_stay"] = p_los[utils.LOS_BIN_LABELS].idxmax(axis=1)
    out["p_long_stay"] = p_los[LONG_STAY].sum(axis=1)
    out["attention_pct"] = percentile(risk, meta["reference_scores"]["at_risk_rf"])
    out["longstay_pct"] = percentile(long, meta["reference_scores"]["long_stay_rf"])
    out["needs_attention"] = risk >= screen_row(meta, "at_risk_rf", ATTENTION_TOP)["threshold"]
    out["long_stay_flag"] = long >= screen_row(meta, "long_stay_rf", LONGSTAY_TOP)["threshold"]
    return out


def featurize(raw: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Raw intake rows -> model features, using utils.add_intake_features so the
    dashboard builds features exactly like training did. If `history` (past
    episodes) is given, prior visits of the same animal ID are counted."""
    raw = raw.copy()
    raw["_new"] = 1
    if history is not None:
        past = history[history["animal_id"].isin(raw["animal_id"])][RAW_COLS].assign(_new=0)
        raw = pd.concat([past, raw], ignore_index=True)
    feats = utils.add_intake_features(raw)
    return feats[feats["_new"] == 1].drop(columns="_new")


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------
def rank_text(pct: float) -> str:
    top = max(1, int(round(100 - pct)))
    return f"top {top}%" if pct >= 50 else f"bottom {max(1, int(round(pct)))}%"


def prob_chart(probs: pd.Series, colors: dict | None = None, title: str = "") -> alt.Chart:
    df = pd.DataFrame({"label": list(probs.index), "p": probs.to_numpy(dtype=float)})
    df["label"] = df["label"].map(lambda s: OUTCOME_LABEL.get(s, s))
    df["text"] = df["p"].map(lambda v: f"{v:.0%}")
    dom = list(df["label"])
    rng = [colors.get(k, GRAY) for k in probs.index] if colors else [RED] * len(df)
    base = alt.Chart(df, title=title).encode(
        y=alt.Y("label:N", sort=dom, title=None),
        x=alt.X("p:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title=None))
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        color=alt.Color("label:N", scale=alt.Scale(domain=dom, range=rng), legend=None))
    return (bars + base.mark_text(align="left", dx=4).encode(text="text:N")).properties(height=34 * len(df) + 20)


def actions(row: pd.Series, animal_type: str) -> list[str]:
    tips = []
    if row["needs_attention"]:
        tips.append("**Needs attention:** schedule an early medical / behavior review and line up "
                    "rescue-partner or foster options before capacity gets tight.")
    if row["p_Return to Owner"] >= 0.25:
        tips.append("**Owner may be looking:** scan for a microchip, check lost-pet reports and "
                    "post on found-pet boards early.")
    if row["long_stay_flag"]:
        tips.append("**Likely long stay:** start promotion early: post several photos (in our "
                    "PetFinder study more photos went with faster adoption), consider foster, "
                    "and feature the animal in adoption events.")
    if row["likely_outcome"] == "Transfer":
        tips.append("**Transfer is common for animals like this:** contact partner groups early.")
    if not tips:
        tips.append("No flags. Standard care and listing workflow.")
    if animal_type == "Dog" and row["needs_attention"]:
        tips.append("_Note: on the 2023-25 test set the needs-attention score worked much better for "
                    "cats than dogs; treat a dog flag as a prompt to look, not a conclusion._")
    return tips


# ---------------------------------------------------------------------------
# Page: intake check
# ---------------------------------------------------------------------------
AGE_UNITS = {"weeks": "week", "months": "month", "years": "year"}


def render_intake(pipes, meta, ep) -> None:
    st.header("Intake check")
    st.caption("Enter what is known when the animal arrives. The models rank this animal against "
               "real 2023-25 Austin intakes they never saw during training.")
    opts = meta["options"]
    with st.form("intake"):
        c1, c2, c3 = st.columns(3)
        with c1:
            animal_type = st.radio("Species", utils.ANIMAL_TYPES, horizontal=True)
            age_n = st.number_input("Age", min_value=0, max_value=30, value=2)
            age_unit = st.selectbox("Age unit", list(AGE_UNITS), index=2)
            sex = st.selectbox("Sex at intake", opts["sex_intake"])
        with c2:
            breed = st.selectbox(f"Breed ({animal_type.lower()})", opts[f"breed_{animal_type}"],
                                 help="Austin's breed labels. Pick the closest; rare breeds are grouped as 'Other' by the model.")
            color = st.selectbox("Color", opts[f"color_{animal_type}"])
            name_known = st.checkbox("Arrived with an owner-known name", value=False)
        with c3:
            intake_type = st.selectbox("Intake type", opts["intake_type"])
            condition = st.selectbox("Intake condition", opts["intake_condition"])
            city = st.selectbox("Found in (city)", opts["found_city"])
            has_addr = st.checkbox("Street address / cross-streets recorded", value=True)
            prior = st.number_input("Previous stays at this shelter", min_value=0, max_value=20, value=0)
            since = st.number_input("Days since last stay ended (if returning)", min_value=0, value=30)
        when = st.date_input("Intake date", value=datetime.now().date())
        submitted = st.form_submit_button("Score this animal", type="primary")
    if not submitted:
        st.info("Fill in the form and press **Score this animal**.")
        return

    age_str = f"{age_n} {AGE_UNITS[age_unit]}{'s' if age_n != 1 else ''}"
    raw = pd.DataFrame([{
        "animal_id": "NEW", "name": "Buddy" if name_known else np.nan,
        "found_location": (city if city == "Outside Jurisdiction"
                           else f"Address in {city} (TX)" if has_addr else f"{city} (TX)"),
        "intake_type": intake_type, "intake_condition": condition, "animal_type": animal_type,
        "sex_intake": sex, "age_intake": age_str, "breed": breed, "color": color,
        "intake_dt": pd.Timestamp(datetime.combine(when, datetime.now().time())), "outcome_dt": pd.NaT,
    }])
    feats = featurize(raw)
    feats["n_prior_intakes"] = prior
    feats["is_return"] = int(prior > 0)
    feats["days_since_last_outcome"] = since if prior > 0 else np.nan
    row = score(feats, pipes, meta).iloc[0]

    st.subheader("Result")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Most likely outcome", OUTCOME_LABEL.get(row["likely_outcome"], row["likely_outcome"]))
    m2.metric("Most likely stay", row["likely_stay"])
    m3.metric("Needs-attention rank", rank_text(row["attention_pct"]),
              delta="FLAG" if row["needs_attention"] else "no flag",
              delta_color="inverse" if row["needs_attention"] else "off")
    m4.metric("Long-stay rank", rank_text(row["longstay_pct"]),
              delta="FLAG" if row["long_stay_flag"] else "no flag",
              delta_color="inverse" if row["long_stay_flag"] else "off")

    a = screen_row(meta, "at_risk_rf", ATTENTION_TOP)
    ls = screen_row(meta, "long_stay_rf", LONGSTAY_TOP)
    st.caption(
        f"Ranks compare this animal with real 2023-25 intakes. A needs-attention flag means the top "
        f"{ATTENTION_TOP:.0%}: on that test set this flag caught {a['recall']:.0%} of animals that were "
        f"later euthanized, and about 1 in {round(1 / a['precision'])} flagged animals was. A long-stay flag means "
        f"the top {LONGSTAY_TOP:.0%}: it caught {ls['recall']:.0%} of 30+ day stays, and "
        f"{ls['precision']:.0%} of flagged animals stayed 30+ days.")

    left, right = st.columns(2)
    with left:
        probs = pd.Series({c: row[f"p_{c}"] for c in utils.OUTCOME_CLASSES})
        st.altair_chart(prob_chart(probs, OUTCOME_COLORS, "Model estimate of each outcome"), use_container_width=True)
        st.caption("Gradient-boosting model (72% accurate on 2023-25). Treat these as rough "
                   "chances, not exact probabilities.")
    with right:
        st.markdown("**Suggested next steps**")
        for tip in actions(row, animal_type):
            st.markdown(f"- {tip}")

    # What did similar animals actually do?
    age_group = feats["age_group"].iloc[0]
    hist = ep[(ep["has_outcome"] == 1) & ep["outcome_group"].isin(utils.OUTCOME_CLASSES) &
              (ep["intake_dt"] >= "2019-01-01")]
    sim = hist[(hist["animal_type"] == animal_type) & (hist["age_group"] == age_group) &
               (hist["intake_type"] == intake_type) & (hist["intake_condition"] == condition)]
    with st.expander(f"What happened to similar animals ({animal_type.lower()}, {age_group}, "
                     f"{intake_type.lower()}, {condition.lower()}) since 2019 — {len(sim):,} stays",
                     expanded=False):
        if len(sim) < 30:
            st.write("Too few similar past stays to summarize.")
        else:
            mix = sim["outcome_group"].value_counts(normalize=True).reindex(utils.OUTCOME_CLASSES, fill_value=0)
            st.altair_chart(prob_chart(mix, OUTCOME_COLORS, "Actual outcomes"), use_container_width=True)
            st.write(f"Median stay: **{sim['los_days'].median():.0f} days**; "
                     f"{(sim['los_days'] >= 30).mean():.0%} stayed 30+ days.")


# ---------------------------------------------------------------------------
# Page: shelter roster
# ---------------------------------------------------------------------------
def render_roster(pipes, meta, ep) -> None:
    st.header("Shelter roster")
    st.caption("Score every animal in care at once and sort by who needs attention first.")
    src = st.radio("Animals to score", ["Animals in care at the end of the Austin data (demo)",
                                        "Upload an intake CSV (Austin open-data format)"])
    if src.startswith("Upload"):
        up = st.file_uploader("Intake CSV", type="csv",
                              help="Same columns as the Austin 'Intakes' export: Animal ID, Name, DateTime, "
                                   "MonthYear, Found Location, Intake Type, Intake Condition, Animal Type, "
                                   "Sex upon Intake, Age upon Intake, Breed, Color.")
        if up is None:
            return
        try:
            raw = utils.clean_intakes(pd.read_csv(up, low_memory=False))
        except (KeyError, ValueError) as e:
            st.error(f"Could not read that file as an Austin intake export: {e}")
            return
        raw["outcome_dt"] = pd.NaT
        feats = featurize(raw[RAW_COLS], history=ep)
    else:
        end = ep["intake_dt"].max()
        feats = ep[(ep["has_outcome"] == 0) & (ep["intake_dt"] > end - pd.Timedelta(days=60))].copy()
        st.caption(f"{len(feats):,} animals arrived in the 60 days before {end:%b %d, %Y} and had no "
                   "recorded outcome by then.")
    if feats.empty:
        st.warning("No animals to score.")
        return
    feats = feats[feats["animal_type"].isin(utils.ANIMAL_TYPES)]
    s = score(feats, pipes, meta)
    tbl = pd.concat([feats[["animal_id", "name", "animal_type", "breed", "age_intake", "intake_type",
                            "intake_condition", "intake_dt"]], s], axis=1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Animals scored", f"{len(tbl):,}")
    c2.metric("Needs attention", f"{int(tbl['needs_attention'].sum()):,}")
    c3.metric("Likely long stay", f"{int(tbl['long_stay_flag'].sum()):,}")
    c4.metric("Likely owner reunions", f"{tbl['p_Return to Owner'].sum():.0f}",
              help="Sum of the model's return-to-owner estimates: a rough expected count.")

    exp = pd.Series({c: tbl[f"p_{c}"].sum() for c in utils.OUTCOME_CLASSES})
    st.altair_chart(
        alt.Chart(exp.rename("n").reset_index().rename(columns={"index": "outcome"}).assign(
            outcome=lambda d: d["outcome"].map(lambda s: OUTCOME_LABEL.get(s, s))),
            title="Expected outcomes for this group (sum of model estimates)")
        .mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("outcome:N", sort=None, title=None), x=alt.X("n:Q", title="animals"),
            color=alt.Color("outcome:N", legend=None, scale=alt.Scale(
                domain=[OUTCOME_LABEL.get(c, c) for c in OUTCOME_COLORS], range=list(OUTCOME_COLORS.values()))))
        .properties(height=170), use_container_width=True)

    f1, f2, f3 = st.columns(3)
    species = f1.multiselect("Species", utils.ANIMAL_TYPES, default=utils.ANIMAL_TYPES)
    only = f2.selectbox("Show", ["Everyone", "Needs attention", "Likely long stay", "Either flag"])
    sort = f3.selectbox("Sort by", ["Needs-attention rank", "Long-stay rank", "Return-to-owner chance",
                                    "Intake date (oldest first)"])
    view = tbl[tbl["animal_type"].isin(species)]
    if only == "Needs attention":
        view = view[view["needs_attention"]]
    elif only == "Likely long stay":
        view = view[view["long_stay_flag"]]
    elif only == "Either flag":
        view = view[view["needs_attention"] | view["long_stay_flag"]]
    key = {"Needs-attention rank": ("attention_pct", False), "Long-stay rank": ("longstay_pct", False),
           "Return-to-owner chance": ("p_Return to Owner", False),
           "Intake date (oldest first)": ("intake_dt", True)}[sort]
    view = view.sort_values(key[0], ascending=key[1])
    show = pd.DataFrame({
        "Animal ID": view["animal_id"], "Name": view["name"].fillna("").str.lstrip("*"),
        "Species": view["animal_type"], "Breed": view["breed"], "Age": view["age_intake"],
        "Intake": view["intake_type"] + " / " + view["intake_condition"],
        "Arrived": view["intake_dt"].dt.date,
        "Needs attention": view["needs_attention"].map({True: "⚑", False: ""}),
        "Attention rank (pct)": view["attention_pct"].round(0),
        "Long stay": view["long_stay_flag"].map({True: "⚑", False: ""}),
        "Long-stay rank (pct)": view["longstay_pct"].round(0),
        "Likely outcome": view["likely_outcome"].map(lambda s: OUTCOME_LABEL.get(s, s)),
        "Owner reunion chance": view["p_Return to Owner"],
    })
    st.dataframe(show, hide_index=True, use_container_width=True, height=480, column_config={
        "Attention rank (pct)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
        "Long-stay rank (pct)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
        "Owner reunion chance": st.column_config.NumberColumn(format="percent"),
    })
    st.download_button("Download this list (CSV)", show.to_csv(index=False).encode(),
                       "shelter_roster_scored.csv", "text/csv")
    st.caption("Rank = percentile among 2023-25 test intakes (100 = highest score). "
               "Flags use the top-10% (attention) and top-20% (long stay) cut-offs from that test set.")


# ---------------------------------------------------------------------------
# Page: photo check
# ---------------------------------------------------------------------------
COMPONENT_LABEL = {"sharpness": "Sharpness", "resolution": "Resolution", "contrast": "Contrast",
                   "exposure": "Exposure (not too dark/bright)", "no_clipping": "No blown-out / black areas",
                   "pet_clarity": "Pet clearly visible", "pet_prominence": "Pet fills the frame"}


def render_photo() -> None:
    from PIL import Image, ImageOps
    st.header("Photo check")
    st.caption("Checks the technical quality of listing photos against PetFinder listing photos used in our study.")
    with st.container(border=True):
        st.markdown(
            "**What our photo study found (PetFinder, 14,993 listings):**\n"
            "- **More photos went with faster adoption.** Each doubling of the photo count went with "
            "~17% lower odds of not being adopted (OR 0.83), after adjusting for the pet's details. "
            "Listings with 1 photo: 32% not adopted; with 4 photos: 26%.\n"
            "- **A technically 'better' photo did not.** Once image resolution was accounted for, our "
            "quality score showed no association with adoption, and a fine-tuned image model added "
            "almost nothing beyond the listing details.\n"
            "- So: use this check to avoid clearly bad photos (dark, blurry, pet tiny or missing), "
            "but your time is better spent posting **several** decent photos than perfecting one.")
    ref = json.loads((ROOT / "image_model" / "results" / "quality_reference.json").read_text())
    use_det = HAS_TORCH and st.toggle("Detect the pet in the photo (slower, first run downloads a model)",
                                      value=HAS_TORCH)
    ups = st.file_uploader("Upload one or more listing photos", type=["jpg", "jpeg", "png"],
                           accept_multiple_files=True)
    if not ups:
        return
    if len(ups) < 3:
        st.warning(f"You uploaded {len(ups)} photo{'s' if len(ups) > 1 else ''}. Listings with more photos "
                   "were adopted faster in our study; aim for at least 3–4.")
    else:
        st.success(f"{len(ups)} photos — good. Multiple photos was the clearest photo-related signal we found.")
    imgs = [ImageOps.exif_transpose(Image.open(up)).convert("RGB") for up in ups]
    dets = None
    if use_det:
        with st.spinner("Looking for the pet in each photo…"):
            dets = detect_pets(imgs)
        use_det = dets is not None
    for i, img in enumerate(imgs):
        f = utils.handcrafted_image_features(img)
        if use_det:
            f.update(dets[i])
        comps = ref if use_det else {k: v for k, v in ref.items() if not k.startswith("pet_")}
        df = pd.DataFrame([f])
        if not use_det:
            df["pet_score"], df["pet_area"] = np.nan, np.nan
        comp = utils._quality_components(df).iloc[0]
        pct = {k: float(percentile(comp[k], q)[0]) for k, q in comps.items()}
        overall = np.mean(list(pct.values()))
        c1, c2 = st.columns([1, 2])
        with c1:
            st.image(img, use_container_width=True)
            st.metric("Overall technical quality", f"{overall:.0f} / 100",
                      help="Average percentile of the components versus PetFinder listing photos.")
        with c2:
            d = pd.DataFrame({"component": [COMPONENT_LABEL[k] for k in pct], "pct": list(pct.values())})
            st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("component:N", sort=None, title=None),
                x=alt.X("pct:Q", scale=alt.Scale(domain=[0, 100]), title="percentile vs. PetFinder photos"),
                color=alt.condition(alt.datum.pct < 25, alt.value(RED), alt.value(GRAY)))
                .properties(height=30 * len(d) + 30), use_container_width=True)
            tips = []
            if pct["sharpness"] < 25:
                tips.append("Looks blurry: hold still, tap to focus on the eyes, use more light.")
            if pct["exposure"] < 25 or pct["no_clipping"] < 25:
                tips.append("Too dark or too bright: shoot near a window or in shade, avoid flash glare.")
            if pct["resolution"] < 25:
                tips.append("Low resolution: upload the original photo, not a screenshot or thumbnail.")
            if use_det and f.get("pet_found", 1) == 0:
                tips.append("The detector could not find a dog or cat: make sure the pet is clearly in frame.")
            elif use_det and pct.get("pet_prominence", 100) < 25:
                tips.append("The pet is small in the frame: move closer or crop.")
            if use_det and f.get("n_people", 0) > 0:
                tips.append("A person is in the photo. That's fine (no association either way in our data).")
            for t in tips or ["No obvious technical problems."]:
                st.markdown(f"- {t}")
        st.divider()


# ---------------------------------------------------------------------------
# Page: insights
# ---------------------------------------------------------------------------
def render_insights(meta) -> None:
    st.header("Insights")
    st.caption("Results on 2023-25 intakes the models never saw, plus the project's main findings. "
               "All findings are associations in historical data, not causes.")

    st.subheader("How good are the models?")
    rows = []
    for task, base in [("outcome", "Outcome (4 classes)"), ("los", "Length of stay (4 bins)")]:
        for k, name in [("rf", "Random forest"), ("gb", "Gradient boosting")]:
            m = meta["models"][f"{task}_{k}"]
            rows.append({"Task": base, "Model": name, "Accuracy": m["accuracy"], "Macro-F1": m["macro_f1"]})
    rows += [{"Task": "Outcome (4 classes)", "Model": "Always guess 'Adoption'", "Accuracy": 0.645, "Macro-F1": 0.196},
             {"Task": "Length of stay (4 bins)", "Model": "Always guess the most common bin", "Accuracy": 0.391,
              "Macro-F1": 0.141}]
    st.dataframe(pd.DataFrame(rows).sort_values(["Task", "Accuracy"]), hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["Accuracy", "Macro-F1"]})
    st.caption("Macro-F1 averages performance over every outcome, so it rewards finding the rare ones "
               "(owner reunions, at-risk animals) instead of only the common one.")

    st.markdown("**If you flag the top k% of intakes, how many cases do you catch?** (2023-25 test set)")
    c1, c2 = st.columns(2)
    for col, name, label in [(c1, "at_risk_rf", "Needs attention (later euthanized)"),
                             (c2, "long_stay_rf", "Long stay (30+ days)")]:
        s = meta["screening"][name]
        d = pd.DataFrame(s["rows"])
        d = pd.DataFrame({"Flag top": d["top"].map("{:.0%}".format), "Cases caught": d["recall"],
                          "Flagged who were cases": d["precision"]})
        col.markdown(f"_{label}: {s['base_rate']:.1%} of test intakes_")
        col.dataframe(d, hide_index=True, use_container_width=True, column_config={
            c: st.column_config.NumberColumn(format="percent") for c in ["Cases caught", "Flagged who were cases"]})

    st.subheader("What drives the predictions?")
    c1, c2 = st.columns(2)
    for col, p, cap in [(c1, ROOT / "outcome_pred" / "results" / "feature_importance_grouped.png", "Outcome model"),
                        (c2, FIG / "fig2_los_drivers.png", "Length-of-stay model")]:
        if p.exists():
            col.image(str(p), caption=cap, use_container_width=True)
    st.markdown(
        "- **Intake type and condition** (stray vs. owner surrender, injured/sick) and **age** carry the most "
        "signal. Age is by far the biggest driver of stay length: young animals leave fastest.\n"
        "- **An owner-known name** goes with owner reunions: those animals often have someone looking for them.\n"
        "- **Species gap:** the needs-attention score works much better for cats than dogs. "
        "Use dog flags as a prompt to look more closely, not as a conclusion.")

    st.subheader("Breed groups (dogs)")
    seg_fig = sorted(FIG.glob("fig3*.png"))
    seg = pd.read_csv(ROOT / "PCA" / "results" / "dog_breed_segments.csv")
    c1, c2 = st.columns([3, 2])
    if seg_fig:
        c1.image(str(seg_fig[0]), use_container_width=True)
    summ = seg.groupby("segment").agg(breeds=("breed_primary", "size"), stays=("n_stays", "sum"),
                                      adoption=("adoption_rate", "median"),
                                      long_stay=("long_stay_share", "median"),
                                      example=("breed_primary", lambda s: ", ".join(s.head(3))))
    c2.dataframe(summ, use_container_width=True, column_config={
        c: st.column_config.NumberColumn(format="percent") for c in ["adoption", "long_stay"]})
    c2.caption("79 dog breeds clustered on 15 shelter statistics (PCA + k-means). Breeds in the "
               "long-stay group may benefit from earlier promotion and foster placement.")
    with st.expander("Look up a breed"):
        b = st.selectbox("Breed", sorted(seg["breed_primary"]))
        r = seg[seg["breed_primary"] == b].iloc[0]
        st.write(f"**{b}** — group {int(r['segment'])}, {int(r['n_stays']):,} stays, "
                 f"adopted {r['adoption_rate']:.0%}, returned to owner {r['return_to_owner_rate']:.0%}, "
                 f"median stay {r['median_stay_days']:.0f} days, {r['long_stay_share']:.0%} stayed 30+ days.")

    st.subheader("Listing photos (PetFinder)")
    fig8 = FIG / "fig8_photo_traits.png"
    c1, c2 = st.columns([3, 2])
    if fig8.exists():
        c1.image(str(fig8), use_container_width=True)
    c2.markdown("- **More photos** went with lower odds of not being adopted (OR 0.83 per doubling).\n"
                "- **Photo 'quality'** showed no association once resolution was accounted for.\n"
                "- An image model fine-tuned on the photos added almost nothing beyond listing details.\n"
                "- **Takeaway:** post several clear photos rather than perfecting one.")

    st.subheader("Limits to keep in mind")
    st.markdown(
        "- Outcomes reflect past shelter decisions and capacity, so the models learn those patterns too.\n"
        "- The needs-attention flag is a prompt for review: most flagged animals were **not** euthanized.\n"
        "- Trained on Austin data (2013-2022); other shelters should re-check performance on their own records.\n"
        "- Photo findings come from a different dataset (PetFinder Malaysia) than the Austin models.")


# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Shelter decision support", page_icon="🐾", layout="wide")
    st.title("🐾 Shelter decision support")
    if not (MODELS / "meta.json").exists():
        st.error("Trained models not found. From the repo root run:\n\n"
                 "`/opt/homebrew/anaconda3/bin/python dashboard/train_models.py`")
        st.stop()
        return
    try:
        pipes, meta = load_models()
    except ModelCompatibilityError as exc:
        st.error(str(exc))
        st.stop()
        return
    ep = load_episodes()

    with st.sidebar:
        page = st.radio("Page", ["Intake check", "Shelter roster", "Photo check", "Insights"])
        st.divider()
        st.caption("Models")
        st.write("Random forest + gradient boosting, tuned by us.")
        st.write(f"**Trained on:** Austin stays before 2023")
        st.write(f"**Tested on:** {meta['tested_on']}")
        st.caption("How to read the scores")
        st.write("Ranks compare an animal with real recent intakes. Flags are prompts for staff "
                 "review; they describe historical patterns, not causes or an animal's worth.")

    if page == "Intake check":
        render_intake(pipes, meta, ep)
    elif page == "Shelter roster":
        render_roster(pipes, meta, ep)
    elif page == "Photo check":
        render_photo()
    else:
        render_insights(meta)


if __name__ == "__main__":
    main()
