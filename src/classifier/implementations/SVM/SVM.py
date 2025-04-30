import os
import time
from typing import Any, Dict, Self
from numpy import float64, int_
from numpy.typing import NDArray
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from src.classifier.abstract_classifier import AbstractClassifier
from skopt.space import Real, Categorical, Integer
import pickle
import copy

class SVM(AbstractClassifier):

    def __init__(self, *args, **kwargs) -> None:
        performance_db_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "data", "performance"
        )
        os.makedirs(performance_db_dir, exist_ok=True)

        super().__init__(*args, **kwargs)

        self.hyperparameter_space = [
            Real(0.1, 10, prior='log-uniform', name='C'),
            Categorical(['linear', 'poly', 'rbf'], name='kernel'),
            Real(0.001, 0.5, prior='log-uniform', name='gamma'),
            Integer(500, 3000, name='max_iter')
        ]

        self.scaler = StandardScaler()
        self.classifier = SVC(
            C=1.0,
            kernel='rbf',
            gamma='scale',
            max_iter=1000,
            tol=1e-3,
            probability=True,
            random_state=42
        )

        self.current_hyperparams = {
            'C': 1.0,
            'kernel': 'rbf',
            'gamma': 'scale',
            'max_iter': 1000
        }

    def _init_hook(self) -> None:
        pass

    def fit(self, X: NDArray[Any], y: NDArray[Any]) -> Self:
        X_scaled = self.scaler.fit_transform(X)
        self.classifier.fit(X_scaled, y)
        return self

    def predict(self, x: NDArray[Any]) -> NDArray[int_]:
        x_scaled = self.scaler.transform(x)
        return self.classifier.predict(x_scaled)

    def predict_proba(self, x: NDArray[Any]) -> NDArray[float64]:
        x_scaled = self.scaler.transform(x)
        return self.classifier.predict_proba(x_scaled)

    def update_hyperparameters(self, hyperparameters: Dict[str, Any]) -> None:
        self.current_hyperparams = hyperparameters
        self.classifier.set_params(**hyperparameters)

    def get_hyperparameters(self) -> Dict[str, Any]:
        return self.current_hyperparams

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        X_scaled = self.scaler.transform(X)
        return self.classifier.score(X_scaled, y)

    def _optimizer_hook(self, hyperparameters: Dict[str, Any]) -> float | None:
        if hyperparameters['C'] > 1000 and hyperparameters['gamma'] < 1e-3:
            return 0.1
        if hyperparameters.get('max_iter', 1000) <= 0:
            return 0.1
        return None

    def save_model(self, filename: str) -> None:
        with open(filename, 'wb') as f:
            pickle.dump(self.classifier, f)

    def load_model(self, filename: str) -> None:
        with open(filename, 'rb') as f:
            self.classifier = pickle.load(f)

    def make_picklable(self, obj):
        safe = copy.deepcopy(obj)
        if hasattr(safe, 'logger'):
            del safe.logger
        return safe


if __name__ == "__main__":
    from src.classifier.trainer.pipeline import BayesianTrainerPipeline

    classifier = SVM()
    classifier = classifier.make_picklable(classifier)

    try:
        pickle.dumps(classifier)
    except Exception:
        pass

    hyperparameter_space = [
        Real(0.1, 10, prior='log-uniform', name='C'),
        Categorical(['linear', 'poly', 'rbf'], name='kernel'),
        Real(0.001, 0.5, prior='log-uniform', name='gamma'),
        Integer(500, 3000, name='max_iter')
    ]

    pipeline = BayesianTrainerPipeline(
        classifier=classifier,
        invalid_param_penalty=0.14,
        n_calls=10
    )
    pipeline.train()