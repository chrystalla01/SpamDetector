from typing import Any, Self
from numpy import float64, int_
from numpy.typing import NDArray
from sklearn.base import check_is_fitted
from sklearn.ensemble import RandomForestClassifier as RandomForestSK
from src.classifier.base import AbstractClassifier
from skopt.space import Integer, Categorical
from src.util.debug import Log
import os
import pickle
from typing import Dict
import copy


class RandomForest(AbstractClassifier):

    def __init__(self, random_state=99, n_estimators=100, max_depth=None, max_features="sqrt", criterion="gini") -> None:
        
      
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.criterion = criterion
    

    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        return self.model_.predict(X)
        
    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        check_is_fitted(self)
        return self.model_.predict_proba(X)

    def _fit_init(self) -> None:
        self.model_ = RandomForestSK(
            random_state=self.random_state,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            max_features=self.max_features,
            criterion=self.criterion
        )

    def _set_params(self, **params) -> Self:
      
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
                

        if getattr(self, "model_", None) is not None:
          
            model_params = {k: v for k, v in params.items() if k in self.model_.get_params()}
            if model_params:
                self.model_.set_params(**model_params)
                
        return self

    def _fit_train(self, X, y) -> Self:
        self.model_.fit(X, y)
        return self

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        return float(self.model_.score(X, y))

    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        return None
    
    

    def _more_tags(self) -> Dict[str, Any]:
        """Define scikit-learn estimator tags."""
        return {
            "binary_only": False,
            "requires_positive_X": False,
            "requires_positive_y": False,
            "X_types": ["2darray"],
            "allow_nan": False,
        }


classifier = RandomForestSK()
pickle.dumps(classifier)

if __name__ == "__main__":
    from src.classifier.trainer.pipeline import BayesianTrainerPipeline
    from src.classifier.trainer.pipeline import GridSearchCVPipeline
    from src.classifier.trainer.pipeline import GBRTPipeline

    hyperparameter_space = [
        Integer(50, 100, name='n_estimators'),
        Integer(3, 10, name='max_depth'),
        Categorical(['sqrt', 'log2'], name='max_features'),
        Categorical(['gini', 'entropy'], name='criterion')
    ]

    classifier = RandomForest(n_estimators=100, max_depth=10, max_features="sqrt", criterion="gini")

    def make_picklable(obj):
        safe = copy.deepcopy(obj)
        if hasattr(safe, 'logger'):
            del safe.logger  
        return safe
    
    classifier = make_picklable(classifier)

    try:
        pickle.dumps(classifier)
    except Exception as e:
        print(f"Pickling failed: {e}")

BayesianTrainerPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=1).train()
    
#GridSearchCVPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, n_jobs=-1, grid_search_cv_folds=8, n_catagories_from_ranges=8).train() # Does not use optimizer function so you wont see progress
    
#GBRTPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()