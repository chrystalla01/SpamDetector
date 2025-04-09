import sys
import os
from typing import Any, List

from numpy import ndarray

from classifier.abstract_classifier import AbstractClassifier

class SVM(AbstractClassifier):

    def __init__(self):
        super().__init__()

    def predict(self, x) -> bool:
        return False
    
    def fit(self, X, y) -> 'SVM':
        return self
    
    def update_hyperparameters(self, hyperparameters: List[Any]) -> None:
        pass
    
    def score(self, X: ndarray, y: ndarray) -> float:
        return 0.1


if __name__ == "__main__":
    model = SVM()
    model.load()
    model._test()