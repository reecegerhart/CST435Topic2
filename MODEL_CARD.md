# Model Card: Income-Insight

## Model details
- **Type:** feed-forward neural network (multi-layer perceptron) for binary classification, built in PyTorch: `[Linear -> activation -> Dropout] x N` followed by a single-logit output and a sigmoid. Trained with Adam and binary cross-entropy, with early stopping on validation loss and temperature scaling for calibration.
- **Selected model:** two hidden layers (128 and 64 units), ReLU, dropout 0.20, learning rate 0.001, weight decay 0.0001, batch size 256, seed 42.
- **Preprocessing:** a scikit-learn `Pipeline` that imputes missing values, standardizes numeric features, and one-hot encodes categorical features. It is fit on the training split only and serialized together with the network, so serving applies exactly the training-time transformation.
- **Owner:** the repository owner (github.com/reecegerhart), solo project for AIT-204 Topic 2.

## Intended use
- **Primary:** an educational demonstration of a tabular classifier and the train, evaluate, serve, and audit loop across three clouds (Streamlit, FastAPI on Render, Supabase).
- **Out of scope:** any real decision about income, hiring, lending, housing, insurance, or eligibility. The model is not validated for individual decisions and must not be the sole basis for any consequential decision.

## Data
- The real **UCI Adult Income** dataset (about 48,800 rows), stored in the Supabase `adult_income` table with a fixed stratified 70/15/15 train, validation, and test split.
- Model inputs: `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, `workclass`, `marital_status`, `occupation`, `relationship`, `native_country`. Target: `income` (`<=50K` or `>50K`).
- `sex` and `race` are stored for the bias audit but are **not** model inputs; the API rejects them in requests.
- The data is a 1994 US census extract and reflects that population and period.

## Metrics (held-out test split, threshold 0.5)
| Metric | Selected model |
| --- | --- |
| Accuracy | 0.858 |
| Precision (>50K) | 0.749 |
| Recall (>50K) | 0.612 |
| F1 (>50K) | 0.673 |
| ROC-AUC | 0.910 |
| Expected calibration error | 0.007 |

Confusion matrix: 5,215 true negatives, 359 false positives, 681 false negatives, 1,072 true positives. The `>50K` class is harder: recall is about 61 percent, so the model misses many high earners. Every run's metrics, confusion matrix, calibration bins, and per-class precision, recall, and F1 are stored in the Supabase `runs` table and shown in the Model Performance tab.

## Feature importance
Permutation importance on the test split (drop in score when a feature is shuffled): marital status 0.067, capital gain 0.040, education number 0.038, age 0.026, occupation 0.017, hours per week 0.015; relationship, capital loss, work class, and native country are lower. Importance shows what the model relies on, not what causes income.

## Fairness statement
The audit computes false positive rate (FPR) and false negative rate (FNR) by protected attribute in SQL (the `audit_rates` view). For `sex` on the selected model:

| Group | FPR | FNR |
| --- | --- | --- |
| Female | 2.4% | 42.9% |
| Male | 8.8% | 38.0% |

Women who actually earn above $50K are more likely to be wrongly predicted `<=50K` (gap of 4.9 points), and men are more likely to be wrongly predicted `>50K` (gap of 6.4 points). The model does not make errors at equal rates across groups. Marital status and relationship can act as proxies for sex. The `race` audit is available in the Bias Audit tab. Proposed mitigations are group-aware decision thresholds and reweighing with proxy ablation (see the README). None has been applied to the selected model, which is not approved for any decision workflow.

## Limitations
- A shallow MLP on ten features; it can miss interactions that a richer model or better features would capture.
- Recall for the `>50K` class is only about 61 percent.
- Calibration is good on this test split but is not a guarantee for other populations or later years.
- The audit uses the binary `sex` and coarse `race` categories in the dataset, which do not capture every group or intersections of groups.
- Sensitive to hyperparameters: too high a learning rate destabilizes training and too few epochs under-fits.

## Ethical considerations
Income is a poor proxy for a person's worth, ability, or creditworthiness, and a classifier trained on historical census data can reproduce historical disparities. Users must be told the model's limits plainly (honesty and stewardship): it is a demonstration, its error rates differ by group, and it should keep a human in the loop for anything that affects a person. The limits and audit results are published in the product itself, not only in documentation.

## Data persisted / not persisted
- **Persisted:** the public Adult Income rows, training runs (hyperparameters and metrics), the serialized model artifact for each run, and one `predictions` row per scored record containing a SHA-256 hash of the model features, the predicted label and probability, the serving run, and a timestamp.
- **Not persisted:** the raw values a user enters or uploads (only a one-way hash is kept), uploaded CSV files, names or contact details, and any protected attribute supplied by a user.
