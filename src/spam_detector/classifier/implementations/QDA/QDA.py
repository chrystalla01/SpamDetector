from typing import Any
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.metrics import accuracy_score
from skopt.space import Real

from spam_detector.classifier.base import AbstractClassifier
import scipy.sparse as sp

class QDA(AbstractClassifier):
    def __init__(self, reg_param: float = 0.0, store_covariance: bool = False):
        self.reg_param = reg_param
        self.store_covariance = store_covariance

    def _convert_input_data(self, X):
        X = check_array(X, accept_sparse=False)  # QDA requires dense input
        return X

    def _fit_init(self):
        self.model_ = QuadraticDiscriminantAnalysis(
            reg_param=self.reg_param,
            store_covariance=self.store_covariance
        )

    def _fit_train(self, X, y):
        X_converted = self._convert_input_data(X)
        self.model_.fit(X_converted, y)
        return self

    def _predict(self, X):
        return self.model_.predict(self._convert_input_data(X))

    def _predict_proba(self, X):
        return self.model_.predict_proba(self._convert_input_data(X))

    def _set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        if hasattr(self, "model_"):
            model_params = {k: v for k, v in params.items() if k in self.model_.get_params()}
            self.model_.set_params(**model_params)
        return self

    def score(self, X, y):
        check_is_fitted(self)
        return accuracy_score(y, self._predict(X))
    
    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        return None
    
if __name__ == "__main__":
    from spam_detector.classifier.trainer.pipeline import BayesianSbertTrainerPipeline
    from spam_detector.classifier.trainer.pipeline import SbertTrainerPipeline
    
    hyperparameter_space = [
        Real(0.001, 0.3, prior='log-uniform', name='reg_param')
    ]

    classifier = QDA()

    pipeline = BayesianSbertTrainerPipeline(
        classifier=classifier,
        hyperparameter_space=hyperparameter_space,
        invalid_param_penalty=0.14,
        n_calls=10
    )
    pipeline.train()
