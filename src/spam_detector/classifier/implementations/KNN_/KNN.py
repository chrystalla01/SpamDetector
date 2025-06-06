from typing import Any
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.metrics import accuracy_score
from spam_detector.classifier.base import AbstractClassifier
import numpy as np
import scipy.sparse as sp
from skopt.space import Integer, Categorical

class KNN(AbstractClassifier):
    def __init__(self, n_neighbors: int = 5, weights = 'uniform', algorithm = 'auto'):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm

    def _fit_init(self):
        self.model_ = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            weights=self.weights, # type: ignore
            algorithm=self.algorithm # type: ignore
        )

    def _fit_train(self, X, y):
        self.model_.fit(X, y)
        return self

    def _predict(self, X):
        return self.model_.predict(X)

    def _predict_proba(self, X): # type: ignore
        return self.model_.predict_proba(X)

    def _set_params(self, **params):
        if hasattr(self, "model_"):
            self.model_.set_params(**params) # Set wrapped model hyperparams 
        return self

    def score(self, X, y): # type: ignore
        check_is_fitted(self)
        return accuracy_score(y, self._predict(X))
    
    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        return None
    
if __name__ == "__main__":
    from spam_detector.classifier.trainer.pipeline import BayesianSbertTrainerPipeline
    hyperparameter_space = [
        Integer(2, 15, name='n_neighbors'),  
        Categorical(['uniform', 'distance'], name='weights'), 
        Categorical(['auto', 'ball_tree', 'kd_tree', 'brute'], name='algorithm') 
    ]

    classifier = KNN()

    pipeline = BayesianSbertTrainerPipeline(
        classifier=classifier,
        hyperparameter_space=hyperparameter_space,
        invalid_param_penalty=0.14,
        n_calls=10
    )
    pipeline.train()