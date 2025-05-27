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
        pred = self.model_.predict(X)
        Log().debug(f"Predicting : {pred}")
        return self.model_.predict(X)
        
    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        probs = self.model_.predict_proba(X)
        Log().debug("Prediction probabilities from LogReg : " + probs)
        return probs
    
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
    # Import should be here to avoid circular import issue when : pipeline is initializing classifier -> classifier imports pipeline -> [x] pipeline is partially initialized
    from src.classifier.trainer.pipeline import BayesianTrainerPipeline
    from src.classifier.trainer.pipeline import GridSearchCVPipeline
    from src.classifier.trainer.pipeline import GBRTPipeline
    
    # Set Hyperparameter space 
    hyperparameter_space = [
            Categorical(['l2', 'l1'], name='penalty'),   
            Real(37, 50, prior='log-uniform', name='C'),
            Categorical(['liblinear', 'newton-cholesky'], name='solver'),
            Integer(4000, 7000, prior='log-uniform', name='max_iter')
        ]
    
    # Pass hyperparam space and any classifier specific params
    classifier = LogisticRegression(random_state=99)
    
    # Call trainer
    BayesianTrainerPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    
    #GridSearchCVPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, n_jobs=8, grid_search_cv_folds=8, n_catagories_from_ranges=8).train() # Does not use optimizer function so you wont see progress
    
    #GBRTPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    
    