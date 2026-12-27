# V21 distribution-shift and prescription-family validation

Online user-provided results: V10 0.19248560219160002, V19 0.1921735167937712, V20 0.19173514822273255. V21 online unknown. This is an experimental development package; V10 remains the verified best.

Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0. Extract the official Herb_Recommendation_2026 dataset and original V16_full.zip as Herb_Recommendation_2026 and V16_exact respectively, beside v17_work, v19_work, v20_work and v21_work.
Run from project root:
  python v17_work/experiment.py
  python v20_work/train.py --epochs 36
  python v20_work/topics.py
  python v21_work/splits.py
  python v21_work/compare.py
  python v21_work/robust.py
  python v21_work/bag.py
  python v21_work/stress_old.py
  python v21_work/evaluate.py
  python v21_work/propensity.py
  python v21_work/evaluate_prop.py

New splits hold out complete formula identities and purge every train formula sharing Jaccard >= 0.60 (or 0.52) with any validation formula. These are deliberately synthetic stress tests, not a claim about the official split. No V10 raw upstream model is available to retrain on new splits; the empirical Bayes proxy and V20 independent models are retrained, hence new split results cannot be interpreted as V21 beating V10. The four splits may overlap with each other; they are not four independent datasets.

V21 modules: latent family prior-shift EM using unlabeled query symptoms; family-bagging with six leave-family-out experts; target covariate propensity weights using unlabeled symptom pattern frequencies. All herb labels used for training are from corresponding training partitions. Validation Jaccard is only used for validation evaluation, not test routing. Selection uses fresh family0/1 and cached grouped/block hard-case stress; remaining folds used for assessment. Earlier folds had been used repeatedly in earlier development; family2/3 preliminary metrics were inspected before final branch comparison, so no untouched holdout is claimed. The two branch comparisons are exploratory.

Historical V10 score cache is top36, scores outside are unknown and zero-filled for blend. V21 only experimental; do not assume online gain. Reproduction of training can differ across BLAS environments.

Optional conservative intersection of frozen branch predictions:
  python v21_work/consensus.py
The recommended experimental artifact is submission_v21_consensus.csv, only 661 rows changed from V10. Its review gain is approximately +0.000100, hard-case gain +0.000254, descriptive CI includes zero, and two review folds are negative. Both larger branch submissions are retained for research inside the package. No V21 variant has sufficient evidence to replace V10 as the final submission. The conservative intersection was added after branch evaluation, so its reported performance is exploratory.
