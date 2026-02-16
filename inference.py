
import numpy as np
from scipy.sparse import csr_matrix

class SafeXMobileClassifier:
    def __init__(self, vocab_path, idf_path, coef_path, intercept_path, scaler_path):
        import json

        with open(vocab_path) as f:
            self.vocab = json.load(f)
        with open(idf_path) as f:
            self.idf = np.array(json.load(f))
        self.coef = np.load(coef_path)
        self.intercept = np.load(intercept_path)
        with open(scaler_path) as f:
            scaler = json.load(f)
            self.scaler_mean = np.array(scaler['mean'])
            self.scaler_scale = np.array(scaler['scale'])

    def _tokenize(self, text):
        # Simple word tokenization
        return text.lower().split()

    def _compute_tfidf(self, text):
        tokens = self._tokenize(text)

        # Compute term frequency
        tf = np.zeros(len(self.vocab))
        for token in tokens:
            if token in self.vocab:
                idx = self.vocab[token]
                if idx < len(self.idf):
                    tf[idx] += 1

        # Apply sublinear tf scaling
        tf = np.log1p(tf)

        # Multiply by IDF
        tfidf = tf * self.idf
        return tfidf

    def predict(self, text, structured_features):
        # Compute TF-IDF
        tfidf = self._compute_tfidf(text)

        # Scale structured features
        structured_scaled = (structured_features - self.scaler_mean) / self.scaler_scale

        # Combine features
        features = np.concatenate([tfidf, structured_scaled])

        # Linear model prediction
        logit = np.dot(features, self.coef) + self.intercept
        prob = 1 / (1 + np.exp(-logit))

        return prob
