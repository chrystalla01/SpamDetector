

from typing import Any, Dict, Self
from numpy import dtype, float64, int_
from numpy.typing import NDArray
from skrules import SkopeRules
from classifier.base import AbstractClassifier
from vectorizer.vectorizers import CountVectorizer, InterpretableVectorizerMixin


class RuleBased(AbstractClassifier):
    
    def __init__(self, vectorizer : InterpretableVectorizerMixin = CountVectorizer()) -> None:
        self.vectorizer = vectorizer
        
    def _predict(self, X: NDArray) -> NDArray:
        return super()._predict(X)
    
    def _predict_proba(self, X: NDArray) -> NDArray:
        pass
    
    def _fit_init(self) -> None:
        self.model_ = SkopeRules(
            feature_names=self.vectorizer.get_feature_names(),
            precision_min=0.5,
            recall_min=0.1,
            n_estimators=30,
            max_depth=5,
            max_features=1.0,
            random_state=99,
            n_jobs=6
        )
    
    def _fit_train(self, X: NDArray, y: NDArray) -> Self:
        self.model_.fit(X, y)
        return self
    
    def score(self, X: NDArray, y: NDArray) -> float:
        return self.model_.f1_score(X)
    
    def _set_params(self: Any, **params) -> Any:
        if getattr(self, "model_", None) is not None:
            self.model_.set_params(**params) # Set wrapped model hyperparams 
        return self
    
    def _optimizer(self, hyperparameters: Dict[str, Any]) -> float | None:
        return None
    
    
if __name__ == "__main__":
    RuleBased()