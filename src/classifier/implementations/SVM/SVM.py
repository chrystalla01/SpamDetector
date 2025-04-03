import sys
import os

from classifier.abstract_classifier import AbstractClassifier


class SVM(AbstractClassifier):

    def __init__(self):
        super().__init__()

    def predict(self, x) -> bool:
        return False
    
    def fit(self, X, y) -> 'SVM':
        return self


if __name__ == "__main__":
    model = SVM()
    model.load()
    model._test()