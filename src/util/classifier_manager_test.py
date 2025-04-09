
from src.classifier.classifier_manager import ClassifierManager
from src.util.debug import Log


if __name__ == "__main__":
    manager = ClassifierManager()
    available = manager.list_classifiers()
    Log().info(f"Available classifiers: {available}")

    classifiers = manager.get_all_classifiers()

    for name, clf in classifiers.items():
        Log().info(f"Testing classifier: {name}")
        try:
            clf._test()
            if hasattr(clf, "_test"):
                clf._test()
                Log().info(f"{name} test passed")
            else:
                Log().warning(f"{name} does not have a `_test()` method")
        except Exception as e:
            Log().error(f"❌ Could not run test for {name}: {e}")