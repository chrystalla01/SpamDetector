import pytest
import numpy as np
from scipy.sparse import csr_matrix

from spam_detector.classifier.base import AbstractClassifier

# Minimal concrete subclass for testing
class DummyClassifier(AbstractClassifier):
    def _predict(self, X):
        pass
    def _predict_proba(self, X):
        pass
    def _fit_init(self):
        pass
    def _fit_train(self, X, y):
        return self
    def score(self, X, y):
        return 0.0
    def _set_params(self, **params):
        return self
    def _optimizer(self, hyperparameters):
        return 0.0

@pytest.fixture
def classifier():
    return DummyClassifier()

def test_preprocess_raw_text(classifier):
    classifier.data_type_ = "RawText"
    text = "Hello world!"
    result = classifier.preprocess_input(text)
    assert result == text

def test_preprocess_sbert_vector(classifier):
    classifier.data_type_ = "SBERTVector"
    text = "Hello world!"
    result = classifier.preprocess_input(text)
    assert isinstance(result, np.ndarray)
    assert result.shape[-1] == 384  # SBertEmbedder returns 384-dim vectors

def test_preprocess_count_vector(classifier):
    classifier.data_type_ = "CountVector"
    text = ["Hello world!"]
    result = classifier.preprocess_input(text)
    assert isinstance(result, csr_matrix)
    assert result.shape[0] == 1

def test_preprocess_tfidf_vector(classifier):
    classifier.data_type_ = "TFIDFVector"
    text = ["Hello world!"]
    result = classifier.preprocess_input(text)
    assert isinstance(result, csr_matrix)
    assert result.shape[0] == 1

def test_preprocess_unsupported_type(classifier):
    classifier.data_type_ = "UnknownType"
    with pytest.raises(ValueError):
        classifier.preprocess_input("Hello world!")

def test_preprocess_no_data_type(classifier):
    if hasattr(classifier, "data_type_"):
        delattr(classifier, "data_type_")
    with pytest.raises(RuntimeError):
        classifier.preprocess_input("Hello world!")