import os
from typing import Any, Dict, Self
from numpy import float64, int_
from numpy.typing import NDArray
from sklearn.naive_bayes import GaussianNB
from src.classifier.trainer.base import SbertVectorDataMixin
from src.classifier.base import AbstractClassifier
from skopt.space import Real, Categorical
from typing import Any, Dict, Self

class NaiveBayes(AbstractClassifier):
    
    def __init__(self, var_smoothing=1e-11, priors=None) -> None:
        # ensure base directory exists first
        performance_db_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 
            "..", "..", "data", "performance"
        )
        os.makedirs(performance_db_dir, exist_ok=True)
        self.var_smoothing = var_smoothing
        self.priors = priors
    
    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        return self.model_.predict(X)
        
    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        return self.model_.predict_proba(X)
    
    def _fit_init(self) -> None:
        self.model_ = GaussianNB(
            priors=self.priors,
            var_smoothing=self.var_smoothing
        )
    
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
    
    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        return None

if __name__ == "__main__":
    # Import should be here to avoid circular import issue
    from src.classifier.trainer.pipeline import BayesianSbertTrainerPipeline, BayesianTextTrainerPipeline, BayesianCountTrainerPipeline
    from src.classifier.trainer.pipeline import _AbstractGridSearchCVPipeline, _AbstractGBRTPipeline
    from src.classifier.trainer.pipeline import SbertTrainerPipeline, TextTrainerPipeline, CountTrainerPipeline
    
    hyperparameter_space = [
        Real(1e-11, 1e-7, prior='log-uniform', name='var_smoothing'),
        Categorical([None, (0.5, 0.5)], name='priors')
    ]
    
    classifier = NaiveBayes(var_smoothing=1e-11, priors=None)
    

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