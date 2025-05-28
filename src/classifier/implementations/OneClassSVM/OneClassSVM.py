import os
from typing import Any, Dict, Self

from sklearn.preprocessing import StandardScaler
from numpy import float64, int_
from numpy.typing import NDArray
from src.classifier.trainer.base import SbertVectorDataMixin
from src.classifier.base import AbstractClassifier
from skopt.space import Real, Categorical
from typing import Any, Dict, Self
from sklearn.svm import OneClassSVM
from sklearn.metrics import f1_score
from src.classifier.base import AbstractClassifier
from sklearn.metrics import accuracy_score

class OneClassSVMClassifier(AbstractClassifier):
    def __init__(self, kernel='rbf', degree=3,gamma='scale', 
                 coef0=0.0, tol=0.001, nu=0.5, shrinking=True, 
                 cache_size=200, verbose=False, max_iter=-1) -> None:
        # ensure base directory exists first
        performance_db_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 
            "..", "..", "data", "performance"
        )
        os.makedirs(performance_db_dir, exist_ok=True)
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.tol = tol
        self.nu = nu
        self.shrinking = shrinking
        self.cache_size = cache_size
        self.verbose = verbose
        self.max_iter = max_iter

        self.data_type= None

        self.scaler = StandardScaler()

    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        X_scaled = self.scaler.transform(X)
        return self.model_.predict(X_scaled)
    
    def set_data_type(self, data_type: str) -> None:
        self.data_type = data_type
    
    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        X_scaled = self.scaler.transform(X)
        decision_scores = self.model_.decision_function(X_scaled)
        # Normalize to 0–1 range using min-max scaling
        min_score, max_score = decision_scores.min(), decision_scores.max()
        probs = (decision_scores - min_score) / (max_score - min_score + 1e-8)
        return probs.reshape(-1, 1)

    
    def _fit_init(self) -> None:
        self.model_ = OneClassSVM(
            kernel=self.kernel,
            degree=self.degree,
            gamma=self.gamma,
            coef0=self.coef0,
            tol=self.tol,
            nu=self.nu,
            shrinking=self.shrinking,
            cache_size=self.cache_size,
            verbose=self.verbose,
            max_iter=self.max_iter
        )
    
    def _fit_train(self, X, y) -> Self:
        print(f"Training with params: kernel={self.kernel}, gamma={self.gamma}, nu={self.nu}")
        X_scaled = self.scaler.fit_transform(X)
        self.model_.fit(X_scaled)
        return self


    def _set_params(self, **params) -> Self:
        for key, value in params.items():
            setattr(self, key, value)
    
        if hasattr(self, "model_"):
                model_params = {k: v for k, v in params.items() if k in self.model_.get_params()}
                if model_params:
                    self.model_.set_params(**model_params)
        return self

    def _optimizer(self, hyperparameters: Dict[str, Any]) -> float | None:
        if hyperparameters.get('max_iter', 1000) <= 0:
            return 0.1
        return None

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        preds = (self._predict(X) == 1).astype(int)
        return float(f1_score(y, preds))



if __name__ == "__main__":
    # Import here to avoid circular imports
    from src.classifier.trainer.pipeline import BayesianSbertTrainerPipeline
    from skopt.space import Real, Categorical, Integer

    hyperparameter_space = [
        Categorical(['rbf', 'linear', 'poly', 'sigmoid'], name='kernel'),
        Integer(2, 5, name='degree'),  # only used for 'poly' kernel
        Real(1e-5, 1e-1, prior='log-uniform', name='gamma'),
        Real(0.0, 1.0, name='coef0'),  # used for 'poly' and 'sigmoid'
        Real(1e-4, 1e-1, prior='log-uniform', name='tol'),
        Real(0.01, 0.9, name='nu'),
        Categorical([True, False], name='shrinking'),
        Integer(100, 1000, name='cache_size'),
        Categorical([False, True], name='verbose'),
        Integer(5000, 20000, name='max_iter')
    ]

    classifier = OneClassSVMClassifier(kernel='rbf', gamma='scale', nu=0.5)

    BayesianSbertTrainerPipeline(
        classifier=classifier,
        hyperparameter_space=hyperparameter_space,
        invalid_param_penalty=0.18,
        n_calls=1
    ).train()