import sys
import os

from ...AbstractClassifier import AbstractClassifier


class SVM(AbstractClassifier):

    def __init__(self):
        super().__init__()
        # Create the directory if it doesn't exist
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)

    def predict(self, x):
        return False
    
    def fit(self, X, y):
        pass


if __name__ == "__main__":
    model = SVM()
    model.save()