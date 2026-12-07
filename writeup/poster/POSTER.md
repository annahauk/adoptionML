# Poster content: Animal Shelter Decision-Support Tool

**Layout.** Use the Stevens template: three columns, red section headers, about one-quarter text.

**Figures.** The figures are in `writeup/poster/figures/`. To regenerate them, run `python writeup/poster/make_poster_figures.py` from the repo root.

---

## TITLE

**Predicting Shelter Outcomes, Stays, and Adoption Speed with Machine Learning**

*(Alternative: "From Intake to Adoption: Machine Learning for Animal Shelter Decision Support")*

## AUTHORS / AFFILIATION

[Names] · AI 595 Applied Machine Learning · [Instructor] · Stevens Institute of Technology

---

## COLUMN 1

### PROBLEM AND MOTIVATION

- US shelters take in millions of animals each year, and staff must decide **who needs attention first**.
- Our questions:
  - **When an animal arrives, can we predict its outcome and how long it will stay?**
  - **Do good or bad listing photos change whether a pet gets adopted?**
- Goal: a decision-support tool that flags animals early. It does not replace staff judgment.

### DATA AND APPROACH

**[Figure 0: `fig0_overview.png`]**

- **Austin Animal Center:** 164k dog and cat stays (2013–2025).
- **PetFinder (Kaggle):** 15k adoption listings with 58k photos.
- **No peeking at the future:**
  - only information known **at intake** is used;
  - the models train on years before 2022, are tuned on 2022, and are **tested once on 2023–25**.
- **We compared 10 model types:**
  - simple: logistic regression, naive Bayes, k-nearest neighbors, decision tree, linear SVM;
  - ensembles: random forest, extra trees, gradient boosting, AdaBoost;
  - a neural network (MLP).
- We tuned all of them and always report a **"guess the most common answer" baseline**.

### RELATED WORK

- A published study reports 91% accuracy, but it used **time in shelter as an input**, which is unknown at intake. That is a cautionary example of data leakage [1].
- Prior XGBoost work on Austin data reports 65% accuracy [1]. Our split is stricter (by time), and we report macro-F1 because the classes are imbalanced.

---

## COLUMN 2: EXPERIMENTAL RESULTS

### 1 · OUTCOME AND LENGTH OF STAY

**[Figure 1: `fig1_test_results.png`]**
*Caption: Our two best tuned models, scored once on 2023–25 animals they never saw (95% CIs). Most animals are adopted, so always guessing "adopted" is already 65% accurate. Macro-F1 weights every class equally, which exposes that guess.*

- **Why we report macro-F1:**
  - accuracy moves only modestly (**65% → 67–72%**) because it's dominated by adoptions;
  - macro-F1 more than doubles (**0.20 → 0.52**): the models actually tell the outcomes apart (adoption, transfer, return to owner, euthanasia).
- **The two models tie on macro-F1.** Gradient boosting is more accurate, while random forest catches more of the rare outcomes.
- **Random forest** finds **77% of animals who will go home to their owner**.
- **At-risk animals are the hardest case.** Flagging the top 10% of risk scores catches **53%** of them.
- **Length of stay** (<1 week, 1–4 weeks, 1–3 months, 3+ months): macro-F1 **0.41 vs. 0.14**.

**[Figure 2: `fig2_los_drivers.png`]**
*Caption: Shuffling a feature and measuring the drop in score shows how much the model relies on it.*

- **Age dominates:** both very young kittens and seniors wait longest.
- **Why stay length is hard to predict:** intake details explain only about **22%** of the variation. The rest depends on what happens *during* the stay, such as medical holds, foster care and adopters visiting.

### 2 · BREED SEGMENTS (PCA)

**[Figure 3: `fig3_breed_segments.png`]**
*Caption: Each dot is a dog breed. We described every breed with 15 shelter statistics (outcome rates, stay length, age, intake type and others), compressed them with PCA, and grouped the breeds with k-means. The plot shows the resulting groups on two of those statistics.*

- **Bully and large guardian breeds** have the longest stays (median 8.5 days; 23% stay 30+ days).
- **Small companion breeds** stay shortest, because owners reclaim them.
- **The segments are reliable at the core and fuzzy at the edges:**
  - 48 of 79 breeds keep their segment in at least 90% of resamples;
  - 83% of breeds stay in the same segment in 2022.
- **Cats:** the clearest structure is age, not coat color. Black cats are adopted slightly less often (**−1.8 points**) than other cats of the same age.

---

## COLUMN 3

### 3 · GOOD VS. BAD PHOTOS: DO THEY MATTER?

**[Figure 7: `fig7_good_vs_bad_photos.png`]**
*Caption: Our photo-quality score combines sharpness, lighting, contrast, resolution, and how clearly and prominently the pet appears (found by an object detector). These are real PetFinder cover photos.*

- **We scored 58k listing photos** and asked: are pets with "good" photos more likely to find a home?
- **We also trained our own model** to tell whether the pet's face is clearly visible.

**[Figure 8: `fig8_photo_traits.png`]**
*Caption: Each row compares listings that are alike in age, breed, health, fee and so on. Left of the dashed line means the trait goes with fewer pets left unadopted. \*Our trained face classifier.*

- **More photos go with fewer pets left behind:**
  - 1 photo: **32%** not adopted after 100 days;
  - 4 photos: **26%** not adopted.
- **A "better" photo did not help.**
  - Our score's small negative link came from **image resolution**, which likely reflects the camera or upload date, not how good the photo looks.
  - Without resolution, there is no effect.
  - We also rated 200 photos ourselves (good / okay / bad) and trained a model to score photos the way a person does. Its score showed **no link** with adoption either.
- **A visible face, a person in the shot, or a clearly detected pet:** no clear effect.
- **Takeaway for shelters:** post **several photos**. What the photo *shows* (the animal itself) matters more than how polished it is.
- *These are associations, not causes:* rescuers may add photos while a pet waits.

### CONCLUSION AND FUTURE WORK

- **Intake data predicts outcomes well** and is useful as an **early-warning flag**. It is weaker for exact stay length, which depends on events after intake.
- **Age is the strongest driver** of both outcomes and stay length.
- **More photos go with fewer pets left behind.** We found no evidence that "better-quality" photos help.
- **Honest evaluation matters:** a time-based test, baselines, and no leaked features.
- **Future work:**
  - estimate days to adoption directly, accounting for animals still in the shelter;
  - calibrate the risk scores;
  - connect the trained models to the shelter dashboard.

### REFERENCES

[1] Thakur et al., *ML Model to Predict Pet Adoption Likelihood*, ICACCTech 2024.
[2] City of Austin, *Austin Animal Center Intakes & Outcomes*, open data portal.
[3] PetFinder.my, *Adoption Prediction*, Kaggle, 2019.
[4] Ren et al., *Faster R-CNN*, NeurIPS 2015.
[5] He et al., *Deep Residual Learning (ResNet)*, CVPR 2016.
[6] Pedregosa et al., *Scikit-learn*, JMLR 2011.

---

### Notes for the team (not for the poster)

- **Every number traces to a results file:**
  - `final_evaluation/results/test_headline_metrics.csv` and `test_outcome_per_class.csv`;
  - `writeup/PROJECT_CONTEXT.md` §6f (importance values, R²) and §6g (segments);
  - `PCA/FINDINGS.md` (stability, 2022 agreement, black cats);
  - `image_model/results/ablation.csv`, `embedding_stacking_cv.csv`, `finetune_stacking_cv.csv` and `holdout.csv`.
- **Reference [1]:** the 65% XGBoost figure is "Parte's work" as cited inside Thakur et al. Either cite the original or drop that bullet.
- **References [2] and [3]:** check the exact titles and years before printing. They are written from memory.
- **Wording:** in speech, call the euthanasia class "at-risk / needs attention". Use "predicts" or "is associated with", never "causes".
- **Figures 7 and 6:** contain real PetFinder listing photos from the public Kaggle dataset. Figure 7 uses only cover photos with no people in them.
- **Photo numbers:**
  - from `image_model/02_photo_effects.ipynb`: the adjusted predicted shares (32.3% vs. 25.8%) and the odds ratios in Figure 8;
  - from `05_face_visibility.ipynb`: the face classifier result.
- **Backup figures, not in the poster layout:** Figures 4–6 cover adoption-speed prediction, CNN fine-tuning and Grad-CAM. Use them in the paper, or as a sidebar if there's space. The headline there: CNN image features predict adoption speed, mostly because they show species and age, and our fine-tuning tied the public model.
