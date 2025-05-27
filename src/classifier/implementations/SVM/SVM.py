import os
from typing import Any, Dict, Self
from numpy.typing import NDArray
from numpy import float64, int_
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from skopt.space import Real, Categorical, Integer
from src.classifier.base import AbstractClassifier

class SVM(AbstractClassifier):
    def __init__(self, C=1.0, kernel='rbf', gamma='scale', max_iter=1000) -> None:
        performance_db_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "data", "performance"
        )
        os.makedirs(performance_db_dir, exist_ok=True)
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.max_iter = max_iter

        self.scaler = StandardScaler()
        self._fit_init()

    def _fit_init(self) -> None:
        self.model_ = SVC(
            C=self.C,
            kernel=self.kernel,
            gamma=self.gamma,
            max_iter=self.max_iter,
            tol=1e-3,
            probability=True,
            random_state=42
        )

    def _fit_train(self, X: NDArray[Any], y: NDArray[Any]) -> Self:
        X_scaled = self.scaler.fit_transform(X)
        self.model_.fit(X_scaled, y)
        return self

    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        X_scaled = self.scaler.transform(X)
        return self.model_.predict(X_scaled)

    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        X_scaled = self.scaler.transform(X)
        return self.model_.predict_proba(X_scaled)

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        X_scaled = self.scaler.transform(X)
        return float(self.model_.score(X_scaled, y))

    def _set_params(self, **params) -> Self:
        for key, value in params.items():
            setattr(self, key, value)

        if hasattr(self, "model_"):
            model_params = {k: v for k, v in params.items() if k in self.model_.get_params()}
            if model_params:
                self.model_.set_params(**model_params)

        return self

    def _optimizer(self, hyperparameters: Dict[str, Any]) -> float | None:
        if hyperparameters['C'] > 1000 and hyperparameters['gamma'] < 1e-3:
            return 0.1
        if hyperparameters.get('max_iter', 1000) <= 0:
            return 0.1
        return None


if __name__ == "__main__":
    from src.classifier.trainer.pipeline import BayesianSbertTrainerPipeline

    classifier = SVM()

    hyperparameter_space = [
        Real(0.1, 2, prior='log-uniform', name='C'),
        Categorical(['linear', 'poly', 'rbf'], name='kernel'),
        Real(0.001, 0.05, prior='log-uniform', name='gamma'),
        Integer(500, 3000, name='max_iter')
    ]

    pipeline = BayesianSbertTrainerPipeline(
        classifier=classifier,
        hyperparameter_space=hyperparameter_space,
        invalid_param_penalty=0.14,
        n_calls=10
    )
    pipeline.train()
