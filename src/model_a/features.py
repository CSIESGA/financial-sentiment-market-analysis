"""Train-only lexical feature pipeline."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.data.data_utils import tokens


def build_pipeline(C=1, class_weight=None, ngram_range=(1, 1)):
    """Return an unfitted sparse TF-IDF + multinomial LR pipeline."""
    return Pipeline([
        ('tfidf', TfidfVectorizer(tokenizer=tokens, token_pattern=None,
                                  lowercase=False, ngram_range=ngram_range,
                                  norm='l2', smooth_idf=True)),
        ('lr', LogisticRegression(C=C, class_weight=class_weight,
                                  solver='lbfgs', max_iter=2000, random_state=42))
    ])
