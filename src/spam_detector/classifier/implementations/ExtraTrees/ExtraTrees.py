from sklearn.ensemble import ExtraTreesClassifier
from spam_detector.classifier.base import AbstractClassifier
from typing import Any, Self
from numpy.typing import NDArray
from numpy import float64, int_
from spam_detector.util.debug import Log

class ExtraTrees(AbstractClassifier):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features='sqrt', random_state=42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _fit_init(self) -> None:
        self.model_ = ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features, # type: ignore
            random_state=self.random_state,
            n_jobs=-1  # speed boost
        )

    def _fit_train(self, X, y) -> Self:
        self.model_.fit(X, y)
        return self

    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        return self.model_.predict(X)

    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        return self.model_.predict_proba(X)

    def _set_params(self: Any, **params) -> Any:
        if hasattr(self, "model_"):
            self.model_.set_params(**params)
        return self

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        return float(self.model_.score(X, y))

    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        return None

if __name__ == "__main__":
    from spam_detector.classifier.trainer.pipeline import BayesianSbertTrainerPipeline
    from skopt.space import Integer, Real, Categorical

    hyperparameter_space = [
        Integer(50, 150, name="n_estimators"),
        Integer(5, 20, name="min_samples_split"),
        Integer(10, 20, name="min_samples_leaf"),
        Categorical(['sqrt', 'log2'], name="max_features"),
        Integer(5, 50, name="max_depth")
    ]
    
    classifier = ExtraTrees(random_state=99)
    
    BayesianSbertTrainerPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    