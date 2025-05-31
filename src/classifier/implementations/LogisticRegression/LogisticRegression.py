from typing import Any, Self
from numpy import  float64, int_
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression as LogisticRegressionSK
from src.classifier.base import AbstractClassifier
from skopt.space import Real, Categorical, Integer

from src.util.debug import Log

class LogisticRegression(AbstractClassifier):
    
    def __init__(self, random_state=99, penalty ="l2", C=0.1, solver="lbfgs", max_iter=100) -> None: # Include all the hyperparams you're setting and want to optimize
        self.random_state = random_state
        self.penalty = penalty
        self.C= float(C) # Need to convert to float for edge sklearn test cases
        self.solver = solver
        self.max_iter = max_iter
    
    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        return self.model_.predict(X)
        
    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        return self.model_.predict_proba(X)
    
    def _fit_init(self) -> None:
        # Instantiate model (have to use model_)
        self.model_ = LogisticRegressionSK(random_state=self.random_state, penalty=self.penalty, C=self.C, solver=self.solver) # type: ignore
        
    def _set_params(self: Any, **params) -> Any:
        # If model has been initialized (since thats what you're setting the params for)
        if getattr(self, "model_", None) is not None:
            self.model_.set_params(**params) # Set wrapped model hyperparams 
        return self
    
    def _fit_train(self, X, y) -> Self:
        self.model_.fit(X, y)
        return self
    
    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:  
        return float(self.model_.score(X, y)) # Return accuracy
    
    def _optimizer(self, hyperparameters : dict[str, Any]) -> float | None: # Customize penalties if necessary
        return None

if __name__ == "__main__":
    # Import should be here to avoid circular import issues
    from src.classifier.trainer.pipeline import BayesianSbertTrainerPipeline, BayesianTextTrainerPipeline, BayesianCountTrainerPipeline
    from src.classifier.trainer.pipeline import _AbstractGridSearchCVPipeline, _AbstractGBRTPipeline
    from src.classifier.trainer.pipeline import SbertTrainerPipeline, TextTrainerPipeline, CountTrainerPipeline

    
    hyperparameter_space = [
        Categorical(['l2', 'l1'], name='penalty'),
        Real(37, 50, prior='log-uniform', name='C'),
        Categorical(['liblinear', 'newton-cholesky'], name='solver'),
        Integer(4000, 7000, prior='log-uniform', name='max_iter')
    ]

    
    classifier = LogisticRegression(random_state=99)

    # Choose appropriate trainer pipeline
    #BayesianSbertTrainerPipeline(
    #    classifier=classifier,
    #    hyperparameter_space=hyperparameter_space,
    #    invalid_param_penalty=0.14,
    #    n_calls=10
    #).train()
    
    SbertTrainerPipeline(classifier=classifier).train()

    # If you're using raw text:
    # BayesianTextTrainerPipeline(
    #     classifier=classifier,
    #     hyperparameter_space=hyperparameter_space,
    #     invalid_param_penalty=0.14,
    #     n_calls=10
    # ).train()
    # If you're using count vectors:
    # BayesianCountTrainerPipeline(
    #     classifier=classifier,
    #     hyperparameter_space=hyperparameter_space,
    #     invalid_param_penalty=0.14,
    #     n_calls=10
    # ).train()

    # For grid search create  custom class 
    # class GridSearchSbertPipeline(_AbstractGridSearchCVPipeline, SbertVectorDataMixin):
    #     def __init__(self, classifier, hyperparameter_space, n_jobs=6, grid_search_cv_folds=5, scoring='accuracy', n_catagories_from_ranges=5):
    #         super().__init__(classifier, hyperparameter_space, grid_search_cv_folds, n_jobs, scoring, n_catagories_from_ranges)

    # # For GBRT optimization create custom class
    # class GBRTSbertPipeline(_AbstractGBRTPipeline, SbertVectorDataMixin):
    #     def __init__(self, classifier, hyperparameter_space, invalid_param_penalty=0.3, n_calls=10, n_jobs=6):
    #         super().__init__(classifier, hyperparameter_space, invalid_param_penalty, n_calls, n_jobs)

    # # custom Grid Search pipeline
    # GridSearchSbertPipeline(
    #     classifier=classifier,
    #     hyperparameter_space=hyperparameter_space,
    #     n_jobs=8,
    #     grid_search_cv_folds=8,
    #     n_catagories_from_ranges=1
    # ).train()

    # # custom GBRT pipeline
    # GBRTSbertPipeline(
    #     classifier=classifier,
    #     hyperparameter_space=hyperparameter_space,
    #     invalid_param_penalty=0.14,
    #     n_calls=10
    # ).train()

    # # If NO OPTIMIZATION is needed:
    # # SbertTrainerPipeline(classifier=classifier).train()
    # # TextTrainerPipeline(classifier=classifier).train()
    # # CountTrainerPipeline(classifier=classifier).train()