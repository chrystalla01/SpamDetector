from typing import Dict
from sklearn.utils.estimator_checks import check_estimator
from sklearn.base import BaseEstimator

from src.classifier.abstract_classifier import AbstractClassifier
from src.classifier.classifier_manager import ClassifierManager
from src.util.debug import Log

def check_is_sklearn_estimator(estimator_instance: BaseEstimator):
    """Checks if the object is a valid sklearn estimator."""
    try:
        check_estimator(estimator_instance)
    except Exception as e: 
        Log().error(f"Estimator check failed: {e}")
    
def test_all_classifiers():
    classifiers: Dict[str, AbstractClassifier] = ClassifierManager().get_all_classifiers()
    for name, classifier in classifiers.items():
        Log().debug(f"Checking  if [{name}] is a valid sklearn estimator")
        check_is_sklearn_estimator(estimator_instance=classifier)
    
    
if __name__ == "__main__":
    test_all_classifiers()