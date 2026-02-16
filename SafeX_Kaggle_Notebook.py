
"""
SafeX Scam Detection - Kaggle Notebook
======================================

This notebook provides a complete, reproducible pipeline for the SafeX scam detection task.
Optimized for Kaggle competitions with strong metrics and multilingual robustness.

Author: Kimi Agent
Date: 2026-02-16
"""

# ============================================================
# CELL 1: Setup & Imports
# ============================================================

import pandas as pd
import numpy as np
import json
import re
import hashlib
import warnings
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score, 
    accuracy_score, precision_recall_curve, confusion_matrix
)
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

print("Setup complete!")

# ============================================================
# CELL 2: Configuration
# ============================================================

CONFIG = {
    'max_features': 40000,
    'ngram_range': (1, 2),
    'min_df': 2,
    'max_df': 0.95,
    'test_size': 0.2,
    'random_state': RANDOM_SEED
}

# Language normalization mapping
LANG_MAP = {
    'English': 'en',
    'English (Malaysian Standard)': 'en',
    'Bahasa Melayu': 'ms',
    'Bahasa Melayu (Pasar/Slang)': 'ms',
    'Bahasa Melayu (Formal - Govt/Bank style)': 'ms',
    'Chinese': 'zh',
    'Chinese (Simplified)': 'zh',
    'Manglish': 'manglish',
    'mixed': 'mixed',
}

print("Configuration loaded!")

# ============================================================
# CELL 3: Text Cleaning Functions
# ============================================================

def remove_code_fences(text):
    """Remove markdown code fences"""
    text = re.sub(r'```[\s\S]*?```', ' ', text)
    text = re.sub(r'`[^`]*`', ' ', text)
    return text

def remove_meta_lines(text):
    """Remove synthetic artifact lines"""
    meta_patterns = [
        r'^Tetapan:.*$', r'^Nada:.*$', r'^Konteks:.*$',
        r'^Teknik:.*$', r'^Platform:.*$', r'^Formatted as.*$',
        r'^AI [Dd]isclaimer.*$', r'^System prompt.*$'
    ]
    lines = text.split('\n')
    cleaned = [l for l in lines if not any(re.match(p, l.strip(), re.I) for p in meta_patterns)]
    return '\n'.join(cleaned)

def normalize_obfuscation(text):
    """Normalize common obfuscation techniques"""
    text = re.sub(r'\b([A-Za-z])\.(?=[A-Za-z]\.)', r'\1', text)
    text = text.replace('\u200b', '').replace('\u200c', '').replace('\u200d', '')
    text = re.sub(r'W\.?h\.?a\.?t\.?s\.?A\.?p\.?p', 'WhatsApp', text, flags=re.I)
    text = re.sub(r'L\.?i\.?n\.?k', 'Link', text, flags=re.I)
    return text

def normalize_placeholders(text):
    """Normalize sensitive info to placeholders"""
    text = re.sub(r'https?://\S+', '<URL>', text)
    text = re.sub(r'www\.\S+', '<URL>', text)
    text = re.sub(r'\+?6?0[\d\-\s]{{8,12}}', '<PHONE>', text)
    text = re.sub(r'01[\d\-\s]{{7,10}}', '<PHONE>', text)
    text = re.sub(r'\S+@\S+\.\S+', '<EMAIL>', text)
    text = re.sub(r'RM[\s]*[\d,]+\.?\d*', '<RM_AMOUNT>', text)
    text = re.sub(r'\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}', '<DATE>', text)
    return text

def add_cjk_spacing(text):
    """Add spacing for CJK tokenization"""
    text = re.sub(r'([\u4e00-\u9fff])([^\u4e00-\u9fff])', r'\1 \2', text)
    text = re.sub(r'([^\u4e00-\u9fff])([\u4e00-\u9fff])', r'\1 \2', text)
    return text

def clean_text(text):
    """Full cleaning pipeline"""
    if pd.isna(text):
        return ""
    text = str(text)
    text = remove_code_fences(text)
    text = remove_meta_lines(text)
    text = normalize_obfuscation(text)
    text = normalize_placeholders(text)
    text = add_cjk_spacing(text)
    text = ' '.join(text.split())
    return text.strip()

def compute_derived_features(text):
    """Compute boolean and numeric features"""
    text_lower = text.lower()
    features = {}

    features['has_url'] = '<URL>' in text or bool(re.search(r'https?://|www\.', text))
    features['has_phone'] = '<PHONE>' in text or bool(re.search(r'01\d|60\d', text))
    features['has_money'] = '<RM_AMOUNT>' in text or bool(re.search(r'RM\s*\d', text))
    features['has_otp'] = bool(re.search(r'\b\d{{4,6}}\b.*?(?:tac|otp)', text_lower))
    features['has_han'] = bool(re.search(r'[\u4e00-\u9fff]', text))
    features['digit_count'] = sum(c.isdigit() for c in text)
    features['exclaim_count'] = text.count('!')

    urgency_kws = ['urgent', 'segera', 'cepat', 'immediate', 'now', 'sekarang']
    features['urgency_kw_count'] = sum(1 for kw in urgency_kws if kw in text_lower)

    return features

print("Text cleaning functions defined!")

# ============================================================
# CELL 4: Load Data
# ============================================================

# Load all datasets (adjust paths for Kaggle)
datasets = {}
files = {
    'safex_v3': '/kaggle/input/safex/safex_comprehensive_50k_v3.csv',
    'safex_checkpoint': '/kaggle/input/safex/safex_comprehensive_50k_v3_checkpoint_50000.csv',
    'safex_seallm': '/kaggle/input/safex/safex_seallm_v3_1.5b_30k_checkpoint_50000.csv',
    'safex_perplexity': '/kaggle/input/safex/safex_perplexity_10k.csv',
    'benign': '/kaggle/input/safex/benign_50k.csv',
    'benign_seallm': '/kaggle/input/safex/benign_seallm_v3_50k.csv'
}

for name, path in files.items():
    try:
        datasets[name] = pd.read_csv(path)
        print(f"Loaded {name}: {len(datasets[name])} rows")
    except:
        print(f"Could not load {name}")

# ============================================================
# CELL 5: Preprocess & Merge
# ============================================================

def normalize_dataset(df, is_scam, source_name):
    """Normalize a dataset to unified schema"""
    df = df.copy()
    df['y'] = 1 if is_scam else 0
    df['label_str'] = 'scam' if is_scam else 'benign'
    df['source_name'] = source_name

    # Normalize type column
    type_col = 'scam_type' if 'scam_type' in df.columns else ('benign_type' if 'benign_type' in df.columns else 'category')
    df['message_type'] = df.get(type_col, 'unknown')

    # Normalize language
    df['language'] = df.get('language', 'unknown').map(LANG_MAP).fillna('other')

    # Clean text
    df['text_clean'] = df['text'].apply(clean_text)

    # Remove empty
    df = df[df['text_clean'].str.len() > 0]

    # Derived features
    derived = df['text_clean'].apply(compute_derived_features)
    derived_df = pd.DataFrame(derived.tolist())
    df = pd.concat([df.reset_index(drop=True), derived_df], axis=1)

    # Select columns
    cols = ['text_clean', 'y', 'label_str', 'message_type', 'language', 
            'has_url', 'has_phone', 'has_money', 'has_otp', 'has_han',
            'digit_count', 'exclaim_count', 'urgency_kw_count']
    return df[[c for c in cols if c in df.columns]]

# Process all datasets
cleaned = []
for name, df in datasets.items():
    is_scam = 'safex' in name
    cleaned.append(normalize_dataset(df, is_scam, name))

# Merge
master_df = pd.concat(cleaned, ignore_index=True)
master_df.rename(columns={{'text_clean': 'text'}}, inplace=True)

# Deduplication
master_df['text_key'] = master_df['text'].str.lower().str.replace(r'\s+', '', regex=True)
master_df = master_df.drop_duplicates(subset=['text_key', 'y'])
master_df = master_df.drop_duplicates(subset=['text_key'], keep='first')

print(f"Final dataset: {len(master_df):,} rows")
print(f"Label distribution: \n{{master_df['y'].value_counts()}}")

# ============================================================
# CELL 6: Train/Eval Split
# ============================================================

X = master_df['text'].values
y = master_df['y'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=CONFIG['test_size'], 
    stratify=y, random_state=CONFIG['random_state']
)

print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")

# ============================================================
# CELL 7: Train Model
# ============================================================

# TF-IDF Vectorizer
tfidf = TfidfVectorizer(
    ngram_range=CONFIG['ngram_range'],
    max_features=CONFIG['max_features'],
    min_df=CONFIG['min_df'],
    max_df=CONFIG['max_df'],
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Logistic Regression
clf = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',
    random_state=RANDOM_SEED,
    n_jobs=-1
)
clf.fit(X_train_tfidf, y_train)

# Predictions
y_pred = clf.predict(X_test_tfidf)
y_prob = clf.predict_proba(X_test_tfidf)[:, 1]

print(f"\nAUC: {{roc_auc_score(y_test, y_prob):.4f}}")
print(f"F1: {{f1_score(y_test, y_pred):.4f}}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Scam']))

# ============================================================
# CELL 8: Threshold Analysis
# ============================================================

precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
best_idx = np.argmax(f1_scores[:-1])

print(f"Optimal threshold: {{thresholds[best_idx]:.3f}} (F1={{f1_scores[best_idx]:.4f}})")

# 3-band policy
mid_threshold = thresholds[best_idx]
high_threshold = 0.7

print(f"\n3-Band Policy:")
print(f"  HIGH (≥{{high_threshold}}): Strong warn")
print(f"  MID ({{mid_threshold:.3f}}-{{high_threshold}}): Suspicious")
print(f"  LOW (<{{mid_threshold:.3f}}): No warn")

# ============================================================
# CELL 9: Visualizations
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ROC Curve
from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={{roc_auc_score(y_test, y_prob):.3f}})')
axes[0].plot([0, 1], [0, 1], 'k--')
axes[0].fill_between(fpr, tpr, alpha=0.3)
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curve')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Precision-Recall
axes[1].plot(recalls, precisions, 'g-', linewidth=2)
axes[1].fill_between(recalls, precisions, alpha=0.3, color='green')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall Curve')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('safex_performance.png', dpi=150)
plt.show()

# ============================================================
# CELL 10: Export Model
# ============================================================

# Save artifacts
vocab = {{k: int(v) for k, v in tfidf.vocabulary_.items()}}
with open('tfidf_vocab.json', 'w') as f:
    json.dump(vocab, f)

with open('tfidf_idf.json', 'w') as f:
    json.dump(tfidf.idf_.tolist(), f)

np.save('model_coef.npy', clf.coef_[0])
np.save('model_intercept.npy', clf.intercept_)

thresholds_config = {{
    'mid': float(mid_threshold),
    'high': float(high_threshold)
}}
with open('thresholds.json', 'w') as f:
    json.dump(thresholds_config, f)

print("Model artifacts exported!")
