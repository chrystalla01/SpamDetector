import os
from typing import Any, Dict, Self
from numpy import float64, int_
from numpy.typing import NDArray
from sklearn.naive_bayes import GaussianNB
from src.classifier.base import AbstractClassifier
from skopt.space import Real, Categorical
from typing import Any, Dict, Self

class NaiveBayes(AbstractClassifier):
    
    def __init__(self, var_smoothing=1e-11,priors=None ) -> None:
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
    
    def _optimizer(self, hyperparameters : dict[str, Any]) -> float | None:
        return None

if __name__ == "__main__":
    # Import should be here to avoid circular import issue when : pipeline is initializing classifier -> classifier imports pipeline -> [x] pipeline is partially initialized
    from src.classifier.trainer.pipeline import BayesianTrainerPipeline
    from src.classifier.trainer.pipeline import GridSearchCVPipeline
    from src.classifier.trainer.pipeline import GBRTPipeline

    hyperparameter_space = [
        Real(1e-11, 1e-7, prior='log-uniform', name='var_smoothing'),
        Categorical([None, (0.5, 0.5)], name='priors') 
        ]
    
    classifier = NaiveBayes(var_smoothing=1e-11, priors=None)
    
    # Call trainer
    BayesianTrainerPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    
    GridSearchCVPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, n_jobs=8, grid_search_cv_folds=8, n_catagories_from_ranges=1).train() # Does not use optimizer function so you wont see progress
    
    GBRTPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()