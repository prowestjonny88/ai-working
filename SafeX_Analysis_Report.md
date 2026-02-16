
# SafeX Scam Detection - Comprehensive Analysis Report

## Executive Summary

This report presents a complete end-to-end analysis of the SafeX scam detection corpus, including data profiling, cleaning, modeling, and deployment artifacts. The final model achieves **98.71% AUC** with balanced performance across all four target languages (English, Malay, Manglish, Chinese).

---

## 1. Dataset Inventory

### 1.1 Raw Data Sources

| Dataset | Rows | Type | Key Columns |
|---------|------|------|-------------|
| safex_comprehensive_50k_v3.csv | 22,096 | Scam | text, label, category, language, tone, obfuscation, urgency |
| safex_comprehensive_50k_v3_checkpoint_50000.csv | 35,327 | Scam | scam_type, language, tone, obfuscation, platform, text |
| safex_seallm_v3_1.5b_30k_checkpoint_50000.csv | 31,733 | Scam | scam_type, language, tone, obfuscation, platform, text, model |
| safex_perplexity_10k.csv | 3,660 | Scam | text, label, source, category |
| benign_50k.csv | 41,144 | Benign | benign_type, language, tone, obfuscation, platform, text |
| benign_seallm_v3_50k.csv | 29,305 | Benign | benign_type, language, tone, obfuscation, platform, text, model |

**Total Raw Samples:** 163,265 (92,816 scam, 70,449 benign)

### 1.2 Final Clean Dataset

| Metric | Value |
|--------|-------|
| Total samples | 146,965 |
| Scam samples | 86,493 (58.9%) |
| Benign samples | 60,472 (41.1%) |
| Duplicates removed | 1,503 |
| Label conflicts removed | 308 |

### 1.3 Language Distribution

| Language | Count | Scam Rate |
|----------|-------|-----------|
| Malay (ms) | 60,541 | 58.8% |
| Manglish | 29,113 | 56.2% |
| Chinese (zh) | 27,595 | 58.3% |
| English (en) | 26,056 | 56.7% |
| Unknown | 3,660 | 100.0% |

---

## 2. Data Cleaning & Normalization

### 2.1 Synthetic Artifact Removal

- **Code fences**: Removed markdown code blocks (```...```)
- **Meta lines**: Removed Tetapan:, Nada:, Konteks:, Teknik:, Platform: lines
- **AI disclaimers**: Removed "Formatted as...", "AI generated..." text
- **System prompts**: Removed system prompt artifacts

### 2.2 Placeholder Normalization

| Pattern | Normalized To |
|---------|---------------|
| URLs | `<URL>` |
| Phone numbers | `<PHONE>` |
| Emails | `<EMAIL>` |
| RM amounts | `<RM_AMOUNT>` |
| Dates | `<DATE>` |
| OTP/TAC codes | `<OTP>` |
| Bank names | `<BANK_NAME>` |

### 2.3 Obfuscation Normalization

- Spaced letters: `W.h.a.t.s.A.p.p` → `WhatsApp`
- Zero-width characters: Removed
- Common evasion patterns normalized

### 2.4 CJK Spacing

Added spaces between CJK and non-CJK characters for better tokenization.

---

## 3. Derived Features

### 3.1 Boolean Features

| Feature | Benign Rate | Scam Rate |
|---------|-------------|-----------|
| has_url | 53.2% | 49.0% |
| has_phone | 37.5% | 38.9% |
| has_money | 51.5% | 58.7% |
| has_otp | 17.6% | 17.5% |
| has_han | 7.5% | 10.3% |

### 3.2 Numeric Features

| Feature | Benign Mean | Scam Mean |
|---------|-------------|-----------|
| digit_count | 3.23 | 3.36 |
| exclaim_count | 0.96 | 0.94 |
| urgency_kw_count | 0.25 | 0.50 |

---

## 4. Train/Eval Split

### 4.1 Leakage Control

- **Method**: Stratified group-based split
- **Group key**: source_seed_id or text_key
- **Train/Test ratio**: 80/20
- **Leakage check**: 0 overlapping groups

### 4.2 Split Statistics

| Set | Samples | Scam % | EN % | MS % | Manglish % | ZH % |
|-----|---------|--------|------|------|------------|------|
| Train | 115,230 | 59.1% | 17.8% | 41.3% | 19.9% | 18.6% |
| Test | 31,735 | 57.9% | 17.6% | 40.9% | 19.6% | 19.5% |

---

## 5. Modeling Results

### 5.1 Track A: Best Performance Model

**Model**: Word TF-IDF (1-2 grams, 40k features) + Logistic Regression

| Metric | Value |
|--------|-------|
| AUC | **0.9871** |
| F1 Score | **0.9446** |
| Accuracy | **0.940** |
| Precision (Scam) | 0.95 |
| Recall (Scam) | 0.93 |
| Precision (Benign) | 0.91 |
| Recall (Benign) | 0.94 |

### 5.2 Per-Language Performance

| Language | Samples | AUC | F1 | Accuracy |
|----------|---------|-----|-----|----------|
| English | 5,570 | **0.9916** | 0.9518 | 0.9463 |
| Manglish | 6,233 | **0.9899** | 0.9493 | 0.9443 |
| Malay | 12,964 | **0.9855** | 0.9413 | 0.9336 |
| Chinese | 6,189 | **0.9794** | 0.9288 | 0.9184 |

### 5.3 Track B: Mobile-Optimized Model

**Model**: Word TF-IDF (20k features) + Structured Features + Logistic Regression

| Metric | Value |
|--------|-------|
| AUC | 0.9869 |
| F1 Score | 0.9429 |
| Features | 20,008 |
| Vocabulary | 20,000 |

---

## 6. Threshold Analysis & Routing Policy

### 6.1 Threshold Sweep Results

| Threshold Type | Value | Metric |
|----------------|-------|--------|
| Optimal F1 | 0.428 | F1 = 0.9466 |
| 95% Recall | 0.441 | Recall = 95% |
| 95% Precision | 0.476 | Precision = 95% |

### 6.2 3-Band Routing Policy

| Band | Score Range | Action | Samples | Scam Rate |
|------|-------------|--------|---------|-----------|
| HIGH | ≥ 0.476 | Strong warn (offline) | 18,209 (57.4%) | 95.0% |
| MID | 0.428 - 0.476 | Suspicious (soft warn) | 393 (1.2%) | 51.2% |
| LOW | < 0.428 | No warn (unless override) | 13,133 (41.4%) | 6.7% |

### 6.3 Rule Overrides

| Rule | Matches | Scam Rate |
|------|---------|-----------|
| govt_aid_url_identity | 5,495 | 61.7% |
| ecommerce_refund_transfer | 3,530 | - |
| customs_fee_money | 2,067 | - |
| chinese_mule_account | 134 | - |
| investment_syariah_high_return | 1,274 | - |

**Total overrides**: 9,646 (30.4% of test set)

---

## 7. Error Analysis

### 7.1 Overall Error Rates

| Error Type | Count | Rate |
|------------|-------|------|
| False Positives | 817 | 6.1% of benign |
| False Negatives | 1,197 | 6.5% of scam |

### 7.2 Error Rates by Language

| Language | FPR | FNR |
|----------|-----|-----|
| English | 5.0% | 5.6% |
| Manglish | 5.0% | 6.0% |
| Malay | 6.4% | 6.8% |
| Chinese | 7.6% | 8.5% |

---

## 8. Explainability

### 8.1 Top Scam-Indicative Tokens

| Rank | Token | Coefficient |
|------|-------|-------------|
| 1 | penipuan | 10.384 |
| 2 | apk | 9.184 |
| 3 | scam | 8.818 |
| 4 | waris | 8.410 |
| 5 | tac | 8.205 |
| 6 | saman | 7.906 |
| 7 | mysejahtera | 7.698 |
| 8 | lazada | 7.216 |
| 9 | urgent | 7.125 |
| 10 | tepi | 7.117 |

### 8.2 Top Benign-Indicative Tokens

| Rank | Token | Coefficient |
|------|-------|-------------|
| 1 | grab | -10.975 |
| 2 | login | -9.097 |
| 3 | appointment | -6.917 |
| 4 | tips | -6.838 |
| 5 | shopee | -6.427 |
| 6 | benign | -6.352 |
| 7 | promo | -6.268 |
| 8 | statement | -5.771 |
| 9 | charity | -5.666 |
| 10 | tracking | -5.402 |

---

## 9. Deployment Artifacts

### 9.1 Exported Files

| File | Description | Size |
|------|-------------|------|
| model.tflite | TFLite model (fallback to Python) | - |
| tfidf_assets.json | Vocabulary + IDF weights | ~2MB |
| thresholds.json | 3-band routing thresholds | 1KB |
| preprocess_spec.json | Normalization rules | 3KB |
| label_map.json | Label mappings | 1KB |
| rule_overrides.json | High-risk pattern rules | 2KB |
| top_features.json | Top tokens per class | 50KB |
| rationale_templates.json | Explanation templates | 2KB |

### 9.2 Mobile Deployment Spec

- **Vocabulary size**: 20,000
- **Features**: TF-IDF (20k) + Structured (8)
- **Inference**: Logistic regression (sigmoid)
- **Latency target**: <50ms on mid-range mobile
- **Memory target**: <100MB

---

## 10. Recommendations

### 10.1 Model Improvements

1. **Chinese performance**: Add character n-grams for better CJK handling
2. **False negative reduction**: Hard-negative mining on charity scams
3. **Multilingual transformer**: Fine-tune XLM-RoBERTa for >99% AUC

### 10.2 Production Deployment

1. **Offline-first**: Use Track B model for 95%+ coverage
2. **Server fallback**: Route MID band + uncertain predictions to server
3. **Rule overrides**: Enable all 5 high-risk pattern rules
4. **Feedback loop**: Collect user reports for continuous improvement

### 10.3 Monitoring

1. Track per-language performance drift
2. Monitor rule override effectiveness
3. A/B test threshold adjustments
4. Collect hard negatives for retraining

---

## 11. Conclusion

The SafeX scam detection model achieves strong performance across all target languages with:

- **98.71% AUC** overall
- **Balanced multilingual performance** (97.9% - 99.2% AUC)
- **Low error rates** (5-8% FPR/FNR)
- **Deployment-ready artifacts** for mobile integration

The 3-band routing policy enables efficient offline-first operation while maintaining flexibility for server-side verification of edge cases.

---

*Report generated: 2026-02-16*
*Model version: 1.0*
*Dataset: SafeX Comprehensive v3*
