
from typing import Any, Dict, List, Self
from numpy import float64, ndarray, int_
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression as LogisticRegressionSK
from src.classifier.abstract_classifier import AbstractClassifier
from skopt.space import Real, Categorical, Integer

class LogisticRegression(AbstractClassifier):
    
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.hyperparameter_space = [
            Categorical(['l2'], name='penalty'),   
            Real(37, 50, prior='log-uniform', name='C'),
            Categorical(['liblinear'], name='solver'),
            Integer(4000, 7000, prior='log-uniform', name='max_iter')
        ]
        self.current_hyperparams = {}
        self.classifier = LogisticRegressionSK(random_state=99) # Make sure to have consistent random state
    
    def _init_hook(self) -> None:
        pass
    
    def predict(self, x: NDArray[Any]) -> NDArray[int_]:
        y_pred: NDArray[Any] = self.classifier.predict(x)
        return y_pred
    
    def predict_proba(self, x: NDArray[Any]) -> NDArray[float64]:
        return self.classifier.predict_proba(x)
        
    def fit(self, X: NDArray[Any], y: NDArray[Any]) -> Self:
        self.classifier.fit(X, y)
        return self
    
    def update_hyperparameters(self, hyperparameters: dict[str, Any]) -> None:        
        self.current_hyperparams = hyperparameters
        # Set parameters
        self.classifier.set_params(**hyperparameters)
        
    def get_hyperparameters(self) -> Dict[str, Any]:
        return self.current_hyperparams
    
    def score(self, X: ndarray, y: ndarray) -> float:
        return float(self.classifier.score(X, y))
    
    def _optimizer_hook(self, hyperparameters : dict[str, Any]) -> float | None:
        return None

if __name__ == "__main__":
    from src.classifier.trainer.pipeline import BayesianTrainerPipeline
    from src.classifier.classifier_manager import ClassifierManager
    classifier = LogisticRegression()
    ## Run first
    BayesianTrainerPipeline(classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    ## Comment first and run second
    #classifier = ClassifierManager().unpickle_classifier(classifier=classifier)
    #classifier._test()
    