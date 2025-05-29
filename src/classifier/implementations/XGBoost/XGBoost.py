from xgboost import XGBClassifier
from src.classifier.base import AbstractClassifier
from typing import Any, Self
from numpy.typing import NDArray
from numpy import float64, int_
from src.util.debug import Log

class XGBoost(AbstractClassifier):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6,
                 subsample=1.0, colsample_bytree=1.0, use_label_encoder=False,
                 eval_metric='logloss', random_state=42) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.use_label_encoder = use_label_encoder
        self.eval_metric = eval_metric
        self.random_state = random_state

    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        return self.model_.predict(X)

    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        return self.model_.predict_proba(X)

    def _fit_init(self) -> None:
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            use_label_encoder=self.use_label_encoder,
            eval_metric=self.eval_metric,
            random_state=self.random_state,
            verbosity=0
        )

    def _set_params(self: Any, **params) -> Any:
        if hasattr(self, "model_"):
            self.model_.set_params(**params)
        return self

    def _fit_train(self, X, y) -> Self:
        self.model_.fit(X, y)
        return self

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        return float(self.model_.score(X, y))

    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        return None


if __name__ == "__main__":
    from src.classifier.trainer.pipeline import BayesianSbertTrainerPipeline
    from skopt.space import Integer, Real, Categorical

    hyperparameter_space = [
        Integer(50, 500, name="n_estimators"),
        Real(0.01, 0.3, prior='log-uniform', name="learning_rate"),
        Integer(3, 10, name="max_depth"),
        Real(0.5, 1.0, name="subsample"),
        Real(0.5, 1.0, name="colsample_bytree")
    ]
    
    classifier = XGBoost(random_state=99)
    
    BayesianSbertTrainerPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    