

import collections
from typing import Any, Dict, List, Self, Tuple, cast
import numpy as np
from numpy import dtype, float64, int_
from numpy.typing import NDArray
from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.multiclass import OneVsRestClassifier
from src.classifier.base import AbstractClassifier
#from src.vectorizer.vectorizers import CountVectorizer, InterpretableVectorizerMixin

import collections.abc
import collections
import six
import sklearn
import sys

from src.util.debug import Log

collections.Iterable = collections.abc.Iterable # type: ignore

sys.modules['sklearn.externals.six'] = six

from skrules import SkopeRules

from imodels import RuleFitClassifier


class RuleBased(AbstractClassifier):
    
    def __init__(self, n_estimators_ensemble = 4, n_estimators = 4, tree_size=4, max_rules = 30, ensemble_voting = 'soft') -> None:
        self.n_estimators_ensemble = n_estimators_ensemble
        self.n_estimators = n_estimators
        self.tree_size = tree_size
        self.max_rules = max_rules
        self.ensemble_voting = ensemble_voting
        
    def _predict(self, X: NDArray) -> NDArray:
        return super()._predict(X)
    
    def _predict_proba(self, X: NDArray) -> NDArray:
        probs = self.model_.predict_proba(X)
        return np.asarray(probs, dtype=np.float64)
    
    def _fit_init(self) -> None:
        # Init estimators in ensemble
        self._estimators = cast(
            List[Tuple[str, BaseEstimator]], [(f"rulefit_{i}", RuleFitClassifier(
                random_state=99,
                n_estimators=self.n_estimators,
                max_rules=self.max_rules,
                tree_size=self.tree_size
            )) for i in range(self.n_estimators_ensemble)])
        
        # Init ensemble, wrapped in a oneVsRestClassifier
        self.model_ = OneVsRestClassifier(VotingClassifier(estimators=self._estimators, voting=self.ensemble_voting)) # type: ignore
    
    def _fit_train(self, X: NDArray, y: NDArray) -> Self:
        Log().debug(f"Fitting on {X}, {y}")
        self.model_.fit(X, y)
        return self
    
    def score(self, X: NDArray, y: NDArray) -> float:
        y_pred = self.model_.predict(X)
        return float(accuracy_score(y, y_pred))
    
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
    
if __name__ == "__main__":
    model = RuleBased()
    #from sklearn.utils._testing import assert_allclose
    #probs_original = model.predict_proba()
    #model_unpickled = pickle.loads(pickle.dumps(model))
    #probs_after = model_unpickled.predict_proba(X_test)

    #assert_allclose(probs_original, probs_after)
    from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
    import cloudpickle as pickle
    from sklearn.utils._testing import assert_allclose
    from src.vectorizer.vectorizers import CountVectorizer
    
    db_conn = EmbeddingsDatabaseConnection()

    X, y = db_conn.get_all_strings_labels()
    X = CountVectorizer().vectorize(X[44000:45000])
    
    est = RuleBased()
    est.fit(np.asarray(X[44000:45000]), y[:44000:45000])

    probs_before = est.predict_proba(np.asarray(X[44000:45000]))
    Log().debug(f"BEFORE: {type(probs_before)}, {probs_before.dtype}")

    est_unpickled = pickle.loads(pickle.dumps(est))

    probs_after = est_unpickled.predict_proba(np.asarray(X[44000:45000]))
    Log().debug(f"AFTER: {type(probs_after)}, {probs_after.dtype}")

    assert_allclose(probs_before, probs_after)
    
    