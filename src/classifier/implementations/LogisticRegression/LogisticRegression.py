from typing import Any, Dict, List, Literal, Optional, Self
from numpy import dtype, float64, ndarray, int_
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn import clone
from sklearn.base import ClassifierMixin, check_array
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression as LogisticRegressionSK
from sympy import Float
from src.classifier.abstract_classifier import AbstractClassifier
from skopt.space import Real, Categorical, Integer

from src.util.debug import Log

class LogisticRegression(AbstractClassifier):
    
    def __init__(self, random_state=99, penalty ="l2", C=0.1, solver="lbfgs") -> None:
        self.random_state = random_state
        self.penalty = penalty
        self.C= float(C)
        self.solver = solver
    
    def predict(self, x: NDArray[Any]) -> NDArray[int_]:
        if getattr(self, "model_", None) is not None:
            return self.model_.predict(x)
        else:
            raise NotFittedError()
    
    def predict_proba(self, x: NDArray[Any]) -> NDArray[float64]:
        if getattr(self, "model_", None) is not None:
            return self.model_.predict_proba(x)
        else:
            raise NotFittedError()
    
    def _fit_init_hook(self) -> None:
        c_ = self.C
        self.model_ = LogisticRegressionSK(random_state=self.random_state, penalty=self.penalty, C=c_, solver=self.solver) # Make sure to have consistent random state
        
    def set_params(self: Any, **params) -> Any:
        if getattr(self, "model_", None) is not None:
            self.model_.set_params(**params) # Set wrapped model hyperparams
            
        # Force-set all params first
        for key, value in params.items():
            setattr(self, key, value)
        self._current_hyperparams = params # Set current hyperparam dict
        #Log().warning(f"C: {params.get('C')}")
        #Log().warning(f"[BEFORE super().set_params] C in params: {params.get('C')}, type: {type(params.get('C'))}")
        super().set_params(**params) # Set the wrappers hyperparameters (which match the __init__ here)
        # Log().debug(f"Updated hyperparams : {self._current_hyperparams}, C: {self.C}")
        return self
    
    def _fit_train_hook(self, X, y) -> Self:
        X = check_array(X, accept_sparse=True)
        #if isinstance(X, (np.ndarray, pd.DataFrame)):
        self.n_features_in_ = X.shape[1]
        #else:
        #    raise ValueError("Input must be a NumPy array or a pandas DataFrame.")
        
        self.model_.fit(X, y)
        return self
    
    def get_params(self, deep: bool = True) -> Dict:
        params = super().get_params(deep=deep)
        #Log().info(f"Returning params : {params}, C: {self.C}")
        return params
    
    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:  # type: ignore
        return float(self.model_.score(X, y))
    
    def _optimizer_hook(self, hyperparameters : dict[str, Any]) -> float | None:
        return None

if __name__ == "__main__":
    # Import should be here to avoid circular import issue when : pipeline is initializing classifier -> classifier imports pipeline -> [x] pipeline is partially initialized
    from src.classifier.trainer.pipeline import BayesianTrainerPipeline
    
    # Set Hyperparameter space 
    hyperparameter_space = [
            Categorical(['l2'], name='penalty'),   
            Real(37, 50, prior='log-uniform', name='C'),
            Categorical(['liblinear'], name='solver'),
            Integer(4000, 7000, prior='log-uniform', name='max_iter')
        ]
    
    # Pass hyperparam space and any classifier specific params
    classifier = LogisticRegression(random_state=99)
    print(classifier.get_params())
    
    # Call trainer
    #BayesianTrainerPipeline(classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    