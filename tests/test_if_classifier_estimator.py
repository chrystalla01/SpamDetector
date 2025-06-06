from typing import Dict
from sklearn.utils.estimator_checks import check_estimator
from sklearn.base import BaseEstimator

from spam_detector.classifier.implementations.RuleBased.RuleBased import RuleBased
from spam_detector.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from spam_detector.classifier.base import AbstractClassifier
from spam_detector.classifier.classifier_manager import ClassifierManager
from spam_detector.util.debug import Log

def check_is_sklearn_estimator(estimator_instance: BaseEstimator):
    """Checks if the object is a valid sklearn estimator."""
    check_estimator(estimator_instance)
    Log().debug(f"Estimator check passed")
    # try:
# 
    # except Exception as e: 
    #     Log().error(f"Estimator check failed: {e}")
    #     return
    
def test_all_stored_classifiers():
    classifiers: Dict[str, AbstractClassifier] = ClassifierManager().get_all_classifiers()
    for name, classifier in classifiers.items():
        Log().debug(f"Inheritance call order: {classifier.__class__.__mro__}")
        Log().debug(f"Checking  if [{name}] is a valid sklearn estimator...")
        check_is_sklearn_estimator(estimator_instance=classifier)

    
if __name__ == "__main__":
    # test_all_stored_classifiers()
    check_is_sklearn_estimator(LogisticRegression())
    from imodels import RuleFitClassifier, SkopeRulesClassifier
    check_is_sklearn_estimator(SkopeRulesClassifier())
    
    #check_is_sklearn_estimator(RuleBased())
    