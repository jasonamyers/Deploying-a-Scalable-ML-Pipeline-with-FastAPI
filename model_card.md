# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

We built this classifier with scikit-learn `1.5.1` on Python `3.10` using a `GradientBoostingClassifier` (`n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, `random_state=42`). Given demographic and employment attributes from the UCI Census Income dataset, it predicts whether someone lands above or below the $50,000 annual income mark (`>50K` vs. `<=50K`). Categorical columns are one-hot encoded with `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`, while the continuous columns go straight in unscaled since tree ensembles don't care about feature scale. Choosing gradient boosting also pays off operationally: the serialized `model/model.pkl` weighs in at just 135 KB (alongside a 2 KB `model/encoder.pkl`), making it easy to version in Git and load quickly in FastAPI.

## Intended Use

This model classifies whether an individual's annual income is above or below $50,000 (`>50K` vs. `<=50K`) using demographic, educational, and employment attributes from the 1994 U.S. Census. Its intended use is population-level socioeconomic analysis, historical income-bracket estimation on comparable census survey records, and benchmarking tabular classifiers on the UCI Adult dataset. It is **not** intended for individual-level lending, hiring, pricing, or eligibility decisions—both because the 1994 income threshold and labor patterns are decades out of date and because the model reflects historical demographic disparities.

## Training Data

The training set comes from the UCI Machine Learning Repository's Census Income (Adult) dataset (`data/census.csv`), which holds 32,561 records across 14 features and the binary `salary` target. Six features are continuous (`age`, `fnlgt`, `education-num`, `capital-gain`, `capital-loss`, and `hours-per-week`) and eight are categorical (`workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, and `native-country`). The classes are noticeably imbalanced: 24,720 rows (75.9%) earn `<=50K` and 7,841 rows (24.1%) earn `>50K`. Missing entries show up as `"?"` in `occupation` (1,843 rows), `workclass` (1,836 rows), and `native-country` (583 rows), and we keep `"?"` as its own category so the model can still score incomplete records cleanly. We split the dataset 80/20 with `train_test_split` stratified on `salary` (`random_state=42`), giving us 26,048 rows for training.

## Evaluation Data

We hold out the remaining 20% of the stratified split—6,513 unseen rows—strictly for evaluation, preserving the same ~75.9% / ~24.1% class balance. At evaluation time, we pass the holdout data through `process_data` with `training=False` using the `OneHotEncoder` and `LabelBinarizer` fitted on the training split so nothing leaks from the test set back into preprocessing. Beyond aggregate scoring, `train_model.py` runs `performance_on_categorical_slice` across all 101 unique categorical values present in the test split and writes the full breakdown to `slice_output.txt`.

## Metrics

With three quarters of the dataset in the `<=50K` bucket, plain accuracy would look flattering even if the model missed a lot of higher earners. Instead, we track **Precision**, **Recall**, and **F1 score** (using `fbeta_score` with `beta=1` and `zero_division=1` in `ml/model.py`) on the positive `>50K` class.

On the 6,513-row holdout set, the model produces the following overall scores:

- **Precision:** `0.7881` — roughly four out of five `>50K` predictions are correct.
- **Recall:** `0.6237` — the model catches about 62.4% of actual `>50K` earners.
- **F1 Score:** `0.6963` — the harmonic mean balancing those precision and recall numbers.

Digging into the slices in `slice_output.txt` shows that aggregate numbers hide real swings across subgroups:

- **Sex:** On `Male` records (`n = 4,355`), the model gets Precision `0.7784`, Recall `0.6319`, and F1 `0.6975`. On `Female` records (`n = 2,158`), Precision climbs to `0.8503` while Recall drops to `0.5796`, landing at F1 `0.6893`.
- **Race:** `White` (`n = 5,533`) sits right around the overall average at F1 `0.7006` (Precision `0.7906`, Recall `0.6291`). `Black` (`n = 662`) has higher Precision (`0.8644`) but lower Recall (`0.5484`, F1 `0.6711`), `Asian-Pac-Islander` (`n = 200`) comes in at F1 `0.6408` (Precision `0.6471`, Recall `0.6346`), and `Amer-Indian-Eskimo` (`n = 73`) falls to F1 `0.4286` (Precision `0.6000`, Recall `0.3333`).
- **Education:** Advanced degrees are much easier for the model to call (`Doctorate` F1 `0.8780`, `Masters` F1 `0.8696`, `Prof-school` F1 `0.8652`, `Bachelors` F1 `0.7877`), while recall drops sharply for `HS-grad` (`n = 2,120`, Recall `0.3038`, F1 `0.4488`) and bottoms out on `7th-8th` (`n = 120`, Recall `0.0000`, F1 `0.0000`).
- **Occupation:** `Prof-specialty` (F1 `0.8213`) and `Exec-managerial` (F1 `0.8066`) lead the pack, whereas `Other-service` (Recall `0.1667`, F1 `0.2759`) and `Transport-moving` (Recall `0.2295`, F1 `0.3500`) trail far behind.

## Ethical Considerations

The dataset feeds sensitive demographic attributes (`sex`, `race`, `native-country`, `marital-status`, `relationship`, and `age`) straight into the model, and the slice numbers reflect the historical disparities baked into 1994 census records. Recall is noticeably lower for women than for men (`0.5796` vs. `0.6319`), and lower for `Black` (`0.5484`) and `Amer-Indian-Eskimo` (`0.3333`) records than for `White` records (`0.6291`). On top of that, the data is heavily skewed toward `White` (85.4%) and `United-States` (89.6%) individuals, leaving smaller groups poorly represented during training. Putting a model like this anywhere near real-world financial or employment decisions would risk locking in—and scaling up—those historical gaps.

## Caveats and Recommendations

- **Retrain on current data before production release:** A $50,000 cutoff from the 1994 U.S. Census no longer maps to modern wage distributions or inflation. Before deploying to production, retrain the model on current, representative data with an updated income threshold.
- **Treat small-slice metrics with caution:** Several rare slices in `slice_output.txt` (like `workclass: Never-worked`, `education: Preschool`, or countries with fewer than 10 holdout rows) report `1.0000` or `0.0000` because `compute_model_metrics` sets `zero_division=1` when a slice has no actual or predicted `>50K` rows. Always pair slice metrics with their sample `Count`, and either collect additional data or bucket rare categories before making subgroup performance commitments in production.
- **Tune hyperparameters and decision thresholds for production goals:** Before shipping a production release, validate the model with k-fold cross-validation, tune `learning_rate`, `max_depth`, and `n_estimators`, and calibrate the classification threshold to match the business trade-off between precision and recall (for example, lowering the threshold if missing `>50K` earners is more costly than false positives).
- **Audit fairness:** Prior to production rollout, evaluate removing protected demographic features (and checking correlated proxies such as `relationship`) to reduce the recall gaps observed across `sex` and `race`. 