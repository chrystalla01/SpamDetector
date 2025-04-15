

from typing import Any, Self
from numpy import dtype, ndarray
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from src.classifier.base import SpamClassifierMixin


class LogisticRegressionMixin(SpamClassifierMixin, LogisticRegression):    

    def custom(self):
        pass
    
if __name__ == "__main__":
    name = ""