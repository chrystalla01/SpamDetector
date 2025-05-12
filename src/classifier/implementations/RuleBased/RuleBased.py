from typing import Any, Dict, Self
import numpy as np
from numpy import dtype, float64, int_
from numpy.typing import NDArray
from scipy import sparse
from sklearn.base import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.metrics import accuracy_score

from src.util.debug import Log

from src.classifier.base import AbstractClassifier
from src.vectorizer.vectorizers import CountVectorizer

from imodels import RuleFitClassifier

class RuleBased(AbstractClassifier):
    
    def __init__(self, n_estimators_ensemble = 4, n_estimators = 4, tree_size=4, max_rules = 30, ensemble_voting = 'soft') -> None:
        self.n_estimators_ensemble = n_estimators_ensemble
        self.n_estimators = n_estimators
        self.tree_size = tree_size
        self.max_rules = max_rules
        self.ensemble_voting = ensemble_voting
        self.set_data_type("count")
    
    # Override
    def predict(self, X) -> NDArray[int_]:
        check_is_fitted(self)
        return self._predict(check_array(X, accept_sparse=True, accept_large_sparse=True))
    
    def _predict(self, X) -> NDArray:
        X = self.preprocess_input(X)
        return np.asarray(self.model_.predict(X))

    # Override
    def predict_proba(self, X) -> NDArray[float64]:
        check_is_fitted(self)
        return self._predict_proba(check_array(X, accept_sparse=True, accept_large_sparse=True))
    
    def _predict_proba(self, X) -> NDArray[float64]:
        X = self.preprocess_input(X)
        return np.asarray(self.model_.predict_proba(X), dtype=np.float64)

    
    # Override
    def fit(self, X, y) -> Self:
        """Method to train the classifier on passed in data and labels
        
        Args:
            X (NDArray[Any]): array of training data (email vectors)
            y (NDArray[Any]): array of training data labels (true (spam) and false (ham) values) 
            
        Returns:
            Self : Trained instance of this concrete classifier
        """
        # Make sure to only initialize once if fit is called multiple times
        if getattr(self, "_initialized", False) is False:
            self._fit_universal_init()
            self._fit_init()
            self._initialized = True
        
        # Necessary check to convert passed in variation of list to numpy arrays
        X, y = check_X_y(X, y, accept_sparse=True, accept_large_sparse=True)
        
        self.n_features_in_ = X.shape[1] # self.n_features_in_ is *necessary* to assign
        
        # Discover unique class labels for DESLib
        self.classes_ = unique_labels(y)
        
        # Call fit training implementation delegated to concrete classifier
        return self._fit_train(X, y)
    
    def _fit_init(self) -> None:
        ## Init estimators in ensemble
        #self._estimators = cast(
        #    List[Tuple[str, BaseEstimator]], [(f"rulefit_{i}", RuleFitClassifier(
        #        random_state=99,
        #        n_estimators=self.n_estimators,
        #        max_rules=self.max_rules,
        #        tree_size=self.tree_size
        #    )) for i in range(self.n_estimators_ensemble)])
        #
        ## Init ensemble
        #self.model_ = VotingClassifier(estimators=self._estimators, voting=self.ensemble_voting) # type: ignore
        self.model_ = RuleFitClassifier(
            random_state=99,
            n_estimators=self.n_estimators,
            max_rules=self.max_rules,
            tree_size=self.tree_size
        )
        
        self.model_.feature_names = CountVectorizer().get_feature_names()
    
    def _fit_train(self, X, y) -> Self:
        X = self.preprocess_input(X)
        self.model_.fit(X, y)
        return self

    
    def score(self, X, y) -> float:
        return float(accuracy_score(y, np.asarray(self.model_.predict(X))))
    
    def _set_params(self: Any, **params) -> Any:
        if getattr(self, "model_", None) is not None:
            self.model_.set_params(**params) # Set wrapped model hyperparams 
        return self
    
    def _optimizer(self, hyperparameters: Dict[str, Any]) -> float | None:
        return None
    
    def _set_state_hook(self, state) -> None:
        pass
    
    def _get_state_hook(self, state) -> None:
        pass

    def set_data_type(self, data_type: str):
        if data_type not in {"count", "sbert", "raw"}:
            raise ValueError(f"{self.__class__.__name__} does not support data type {data_type}")
        self.data_type_ = data_type

    
    #def get_rules(self) -> List[str]:
    #    if getattr(self, "model_", None) is not None:
    #        rules = [
    #            () 
    #            for name, estimator in self._estimators]
    #
    #def _get_rules_from_estimator(self, estimator : Tuple[str, RuleFitClassifier]) -> DataFrame:
    #    Log().debug(f"Getting rules from {estimator[0]}", self)
    #    return estimator[1]._get_rules()  # type: ignore
        
    
if __name__ == "__main__":
    from skopt.space import Real, Categorical, Integer
    from src.classifier.trainer.pipeline import BayesianTextTrainerPipeline, SbertTrainerPipeline, CountTrainerPipeline
    
    hyperparameter_space = [
        Integer(1, 40, name='n_estimators'),
        Integer(2, 40, prior='log-uniform', name='tree_size'),
        #Categorical(['hard', 'soft'], name='ensemble_voting'),
        Integer(30, 5000, prior='log-uniform', name='max_rules')
    ]
    
    classifier = RuleBased()
    CountTrainerPipeline(classifier=classifier).train()
    

    
    