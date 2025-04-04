
from typing import Any, List
from numpy import ndarray
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression
from classifier.abstract_classifier import AbstractClassifier
from skopt.space import Real, Categorical, Integer
from classifier.trainer.pipeline import DefaultTrainerPipeline

class LogisticRegression_c(AbstractClassifier):
    
    def _init_hook(self) -> None:
        self.hyperparameter_space = [
            Categorical(['l1', 'l2', 'elasticnet'], name='penalty'),
            Real(1e-5, 100, prior='log-uniform', name='C'),
            Categorical(['liblinear', 'newton-cholesky' , 'sag', 'saga', 'lbfgs'], name='solver'),
            Integer(2000, 4000, name='max_iter')
        ]
        self.classifier = LogisticRegression(random_state=99)
    
    def predict(self, x: ndarray) -> bool:
        y_pred: npt.NDArray[Any] = self.classifier.predict(x)
        return bool(y_pred[0])
        
    def fit(self, X: ndarray, y: ndarray) -> None:
        self.classifier.fit(X, y)
    
    def update_hyperparameters(self, hyperparameters: List[Any]) -> None:
        # Recreate classifier to clean trained data
        self.classifier = LogisticRegression(random_state=99)

        param_names = [space.name for space in self.hyperparameter_space]
        param_dict = dict(zip(param_names, hyperparameters))

        self.classifier.set_params(**param_dict)
    
    def score(self, X: ndarray, y: ndarray) -> float:
        return float(self.classifier.score(X, y))

if __name__ == "__main__":
    pipeline = DefaultTrainerPipeline()
    pipeline.register_classifier(LogisticRegression_c())
    pipeline.train()