

from spam_detector.classifier.classifier_manager import ClassifierManager
from spam_detector.util.debug import Log


def test_load_classifiers():
    manager = ClassifierManager()
    available = manager.list_classifiers()
    Log().info(f"Available classifiers: {available}")

    classifiers = manager.get_all_classifiers()

    for name, clf in classifiers.items():
        Log().info(f"Testing classifier: {name}")
        try:
            if hasattr(clf, "_test"):
                clf._test()
            else:
                Log().warning(f"{name} does not have a `_test()` method")
        except Exception as e:
            Log().error(f"Could not run test for {name}: {e}")
            
def test_predict_logistic_regression():
    manager = ClassifierManager()
            
if __name__ == "__main__":
    test_load_classifiers()