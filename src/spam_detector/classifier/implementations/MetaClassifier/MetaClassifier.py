import os
import numpy as np
from typing import Any, Dict, List, Optional, Self, Union
from numpy import float64, int_
from numpy.typing import NDArray
from lightgbm import LGBMClassifier
from spam_detector.classifier.base import AbstractClassifier
from skopt.space import Real, Integer, Categorical
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
import scipy.sparse as sp
from sklearn.metrics import accuracy_score
from sklearn.utils.validation import check_array

class MetaClassifier(AbstractClassifier):
    
    def __init__(self, num_leaves: int = 31, max_depth: int = -1, learning_rate: float = 0.1, 
                 boosting_type: str = 'gbdt', n_estimators: int = 100, random_state: int = 42) -> None:
        """Initialize the LightGBM classifier with default parameters."""
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.learning_rate = float(learning_rate)
        self.boosting_type = boosting_type
        self.n_estimators = n_estimators
        self.random_state = random_state
    
    def _convert_input_data(self, X):
        """Convert input data to a format LightGBM can process efficiently."""
        X = check_array(X, accept_sparse=True)
        if sp.issparse(X) and not isinstance(X, sp.csr_matrix):
            return X.tocsr()
        return X
    
    def _fit_train(self, X, y):
        """Train the underlying LightGBM model with properly formatted data."""
        X_converted = self._convert_input_data(X)
        self.model_.fit(X_converted, y)
        return self
    
    def _predict(self, X):
        """Predict class labels for X."""
        X_converted = self._convert_input_data(X)
        return self.model_.predict(X_converted)
    
    def _predict_proba(self, X):
        """Predict class probabilities for X."""
        X_converted = self._convert_input_data(X)
        return self.model_.predict_proba(X_converted)
    
    def _fit_init(self) -> None:
        """Initialize the underlying LightGBM model."""
        self.model_ = LGBMClassifier(
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            boosting_type=self.boosting_type,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            verbose=-1
        )

    def _set_params(self, **params) -> Self:
        """Set the parameters of this estimator."""
        # Update instance attributes
        for key, value in params.items():
            setattr(self, key, value)
        
        # If model has been initialized update its parameters too
        if hasattr(self, "model_"):
            # Filter params to only include those that the model accepts
            model_params = {k: v for k, v in params.items() if k in self.model_.get_params()}
            if model_params:
                self.model_.set_params(**model_params)
        
        return self
    
    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        """Return the mean accuracy on the given test data and labels."""
        check_is_fitted(self)
        X_converted = self._convert_input_data(X)
        y_pred = self.model_.predict(X_converted)
        return accuracy_score(y, y_pred)
    
    def _optimizer(self, hyperparameters: Dict[str, Any]) -> Optional[float]:
        """Validation function for hyperparameters."""
        # Example: Validate max_depth vs num_leaves
        if hyperparameters.get('max_depth', -1) > 0 and \
           hyperparameters.get('max_depth', 0) > hyperparameters.get('num_leaves', 1):
            return 0.1  # penalty for invalid combination
        return None

class MetavoterKNORAU(MetaClassifier):
    
    def __init__(self, num_leaves: int = 31, max_depth: int = -1, learning_rate: float = 0.1, boosting_type: str = 'gbdt', n_estimators: int = 100, random_state: int = 42) -> None:
        super().__init__(num_leaves, max_depth, learning_rate, boosting_type, n_estimators, random_state)

class MetavoterKNORAE(MetaClassifier):
    
    def __init__(self, num_leaves: int = 31, max_depth: int = -1, learning_rate: float = 0.1, boosting_type: str = 'gbdt', n_estimators: int = 100, random_state: int = 42) -> None:
        super().__init__(num_leaves, max_depth, learning_rate, boosting_type, n_estimators, random_state)
        
class MetavoterKNORABI(MetaClassifier):
    
    def __init__(self, num_leaves: int = 31, max_depth: int = -1, learning_rate: float = 0.1, boosting_type: str = 'gbdt', n_estimators: int = 100, random_state: int = 42) -> None:
        super().__init__(num_leaves, max_depth, learning_rate, boosting_type, n_estimators, random_state)
        
class MetavoterMETADES(MetaClassifier):
    
    def __init__(self, num_leaves: int = 31, max_depth: int = -1, learning_rate: float = 0.1, boosting_type: str = 'gbdt', n_estimators: int = 100, random_state: int = 42) -> None:
        super().__init__(num_leaves, max_depth, learning_rate, boosting_type, n_estimators, random_state)

if __name__ == "__main__":
    from spam_detector.classifier.trainer.pipeline import MetavoterBayesianPipeline
    hyperparameter_space = [
        Integer(300, 800, name='num_leaves'),  
        Integer(30, 60, name='max_depth'),     
        Real(0.01, 0.3, prior='log-uniform', name='learning_rate'),
        Categorical(['gbdt'], name='boosting_type'), 
        Integer(10, 4000, name='n_estimators')
    ]

    classifier = MetaClassifier(random_state=99)

    pipeline = MetavoterBayesianPipeline(
        classifier=classifier,
        hyperparameter_space=hyperparameter_space,
        invalid_param_penalty=0.14,
        n_calls=10
    )
    pipeline.train()