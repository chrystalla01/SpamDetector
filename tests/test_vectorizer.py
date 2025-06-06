from typing import Any, List
import numpy as np

from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.vectorizers.vectorizers import CountVectorizer, SBertEmbedder, TfidfNgramVectorizer
from spam_detector.util.debug import Log

def test_SBERT(text : str) -> np.ndarray:
    return SBertEmbedder().vectorize(text)

def test_loading_tfidf(X : List):# Should refuse to fit and print that it was loaded from pickl. Run train_vectorizers.py in scripts if not
    TfidfNgramVectorizer().fit(X)
    Log().debug(f"{TfidfNgramVectorizer().get_feature_names()[400:404]}")
    
def test_loading_count(X : List):
    CountVectorizer().fit(X)
    Log().debug(f"{CountVectorizer().get_feature_names()[400:404]}")

if __name__ == "__main__":
    Log().debug(f"SBERT embedding : {test_SBERT('Some test text')}")
    X, y = EmbeddingsDatabaseConnection().get_all_strings_labels()
    test_loading_tfidf(X)
    test_loading_count(X)