from sklearn.neural_network import MLPClassifier
from spam_detector.classifier.base import AbstractClassifier
from typing import Any, Self
from numpy.typing import NDArray
from numpy import float64, int_
from spam_detector.util.debug import Log

class MLP(AbstractClassifier):
    def __init__(self, hidden_layer_sizes=(100,), activation='relu', solver='adam',
                 alpha=0.0001, learning_rate_init=0.001, max_iter=200, random_state=99, early_stopping=False) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.early_stopping = early_stopping

    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        return self.model_.predict(X)

    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        return self.model_.predict_proba(X)

    def _fit_init(self) -> None:
        self.model_ = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation, # type: ignore
            solver=self.solver, # type: ignore
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=self.early_stopping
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
    from spam_detector.classifier.trainer.pipeline import SbertTrainerPipeline, BayesianSbertTrainerPipeline
    from skopt.space import Integer, Real, Categorical

    hyperparameter_space = [
        Integer(64, 512, name="hidden_layer_sizes"),
        Real(1e-5, 1e-1, prior='log-uniform', name="alpha"),
        Real(1e-4, 1e-1, prior='log-uniform', name="learning_rate_init"),
        Categorical(['relu', 'tanh'], name="activation"),
        Categorical(['lbfgs', 'adam', ], name="solver"),
        Integer(100, 500, name="max_iter")
    ]
    
    classifier = MLP(random_state=99, hidden_layer_sizes=(256, 256, 256), alpha=1e-5, learning_rate_init=1e-4, max_iter=300, activation='relu', early_stopping=True)
    #classifier = MLP(random_state=99)
    
    SbertTrainerPipeline(classifier=classifier).train()
    #BayesianSbertTrainerPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    
    