
from src.classifier.classifier_manager import ClassifierManager


if __name__ == "__main__":
    manager = ClassifierManager()
    available = manager.list_classifiers()
    print("Available classifiers:", available)

    for name, clf in manager.classifiers.items():
        print(f"\nTest classifier: {name}")
        instance = clf
        try:
            instance._test()
        except Exception as e:
            print(f"Could not run {name} model: {e}")