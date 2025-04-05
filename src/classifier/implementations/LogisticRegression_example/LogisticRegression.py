
from typing import Any, Dict, List
from numpy import ndarray
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression
from classifier.abstract_classifier import AbstractClassifier
from skopt.space import Real, Categorical, Integer
from classifier.trainer.pipeline import DefaultTrainerPipeline

class LogisticRegression_c(AbstractClassifier):
    
    def _init_hook(self) -> None:
        self.hyperparameter_space = [
            Categorical(['l1'], name='penalty'),
            Real(18, 100, prior='log-uniform', name='C'),
            Categorical(['liblinear'], name='solver'),
            Integer(2000, 8000, name='max_iter')
        ]
        self.classifier = LogisticRegression(random_state=99)
    
    def predict(self, x: ndarray) -> bool:
        y_pred: npt.NDArray[Any] = self.classifier.predict(x)
        return bool(y_pred[0])
        
    def fit(self, X: ndarray, y: ndarray) -> None:
        self.classifier.fit(X, y)
    
    def update_hyperparameters(self, hyperparameters: dict[str, Any]) -> None:
        # Recreate classifier to clean trained data
        self.classifier = LogisticRegression(random_state=99)
        
        # Set parameters
        self.classifier.set_params(**hyperparameters)
    
    def score(self, X: ndarray, y: ndarray) -> float:
        return float(self.classifier.score(X, y))
    
    def _optimizer_hook(self, hyperparameters : dict[str, Any]) -> float | None:
        return None

if __name__ == "__main__":
    pipeline = DefaultTrainerPipeline(classifier=LogisticRegression_c())
    pipeline.train()