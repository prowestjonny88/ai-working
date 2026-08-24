# SafeX Scam-Detection Model Experiments

This repository contains machine-learning experiments, exported classifier artifacts, and supporting analysis related to the SafeX scam-detection project. It is **not** the complete SafeX Android application and should not be represented as a standalone deployed product.

## What Is Actually Here

- A Python training/notebook-style script: [`SafeX_Kaggle_Notebook.py`](./SafeX_Kaggle_Notebook.py).
- An exported-artifact inference helper: [`inference.py`](./inference.py).
- Full-size and mobile-oriented logistic-regression coefficients, TF-IDF vocabularies, IDF weights, and scaler configuration.
- Thresholds, preprocessing specifications, rule overrides, label mappings, analysis reports, evaluation graphics, and an approximately 19.8 MB committed test-split CSV.

| Artifact group | Files | Observed purpose |
| --- | --- | --- |
| Mobile vocabulary and IDF | `mobile_tfidf_vocab.json`, `mobile_tfidf_idf.json` | 20,000 text features |
| Mobile classifier | `mobile_coefficients.npy`, `mobile_intercept.npy` | 20,000 TF-IDF plus eight structured features |
| Feature scaling | `mobile_scaler.json`, `preprocess_spec.json` | Structured-feature normalization |
| Larger classifier | `model_coefficients.npy`, `model_intercept.npy`, `tfidf_vocab.json`, `tfidf_idf.json` | Separate 40,000-feature experiment |
| Routing configuration | `thresholds.json`, `rule_overrides.json`, `label_map.json` | Documented high/mid/low score bands |

## Relationship to SafeX

These experiments relate to the wider [SafeX team project](https://github.com/fuchuin19/SafeX---Your-AI-powered-and-real-time-safety-expert). They do not establish ownership of the complete application, deployment, user experience, or other teammates' work.

## Model and Authorship Provenance

The existing code describes word-level TF-IDF plus logistic regression, with a mobile variant using eight structured features. These are classical machine-learning models, not proof of a custom pretrained large-language model.

The training script identifies its author as `Kimi Agent`. Its generation/adaptation history, human contribution boundaries, and exact training environment remain unverified. Treat the notebook and reports as AI-assisted artifacts until provenance is confirmed; do not attribute all generated material to one human author. No separately documented pretrained-model checkpoint is included.

## Dataset Provenance, Licensing, and Privacy

The analysis report names six upstream CSV inputs and describes synthetic-artifact cleanup. The original creators, permissions, and dataset licences are not established here.

**Licence/provenance requires confirmation.** No repository licence is present, and permission to redistribute `test_split.csv`, training inputs, or derived vocabularies has not been verified.

The public test split is approximately 19.8 MB. Manually review it for real personal data, contact information, identifiers, licensing restrictions, and third-party ownership before redistributing or presenting it. Documented placeholder replacement does not independently prove that every committed row is anonymized.

## Environment

The original Python/package versions were not recorded. Use a supported Python 3 environment and the unpinned dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the virtual environment using the command appropriate for your operating system.

## Reproduce an Inference Example

The mobile helper consumes a text string and eight numeric features ordered as: `has_url`, `has_phone`, `has_money`, `has_otp`, `has_han`, `digit_count`, `exclaim_count`, and `urgency_kw_count`.

```python
import numpy as np

from inference import SafeXMobileClassifier

classifier = SafeXMobileClassifier(
    vocab_path="mobile_tfidf_vocab.json",
    idf_path="mobile_tfidf_idf.json",
    coef_path="mobile_coefficients.npy",
    intercept_path="mobile_intercept.npy",
    scaler_path="mobile_scaler.json",
)

message = "Urgent: verify your account now"
features = np.array([0, 0, 0, 0, 0, 0, 0, 2], dtype=float)
print(f"Scam-class probability: {float(classifier.predict(message, features)):.4f}")
```

This demonstrates artifact loading, not a validated production safety decision.

## Evaluation Claims and Limitations

The [existing report](./SafeX_Analysis_Report.md) describes a 146,965-row cleaned corpus, a 31,735-row test split, AUC 0.9871, and F1 0.9446. These are **repository-reported offline results, not independently reproduced or externally validated**.

- The notebook expects six absent datasets under `/kaggle/input/safex/`, so training is not reproducible end to end from this repository alone.
- The report describes grouped leakage control, but the checked-in notebook uses `train_test_split(..., stratify=y)`; reconcile this discrepancy before relying on leakage claims.
- Dataset licences, provenance, synthetic-data share, independent validation, and committed-row privacy require manual confirmation.
- The Android document is a deployment proposal with illustrative snippets; it does not demonstrate a completed mobile integration.
- Reported latency and memory values are targets unless supported by reproducible benchmarks.

## Supporting Evidence

- [Analysis report](./SafeX_Analysis_Report.md)
- [Android deployment proposal](./Deployment_Plan_Android.md)
- [Model performance visualization](./model_performance.png)
- [Dataset overview visualization](./eda_overview.png)
- [Derived-feature visualization](./derived_features.png)

## Current Status

Experiment code and classifier artifacts exist. Dataset provenance, training reproducibility, privacy review, and precise human/AI authorship boundaries remain open. Treat this as supporting evidence for SafeX, not an independently verified production product.
