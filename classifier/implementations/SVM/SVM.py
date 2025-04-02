import sys
import os

from classifier.AbstractClassifier import AbstractClassifier


class SVM(AbstractClassifier):

    def __init__(self):
        super().__init__()

    def predict(self, x):
        return False
    
    def fit(self, X, y):
        pass


if __name__ == "__main__":
    model = SVM()
    model.load()
    model._test()