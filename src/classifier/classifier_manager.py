import os
import importlib
import traceback

class ClassifierManager:
    """
    Automatically discovers and loads classifiers from the implementations folder.
    Structure for each classifier:

    classifier/
        implementations/
            <ClassifierName>/
                <ClassifierName>.py
    """

    def __init__(self):
        self.classifiers = {}
        self.load_classifiers()

    def load_classifiers(self) -> None:
        base_path = os.path.join(os.path.dirname(__file__), 'implementations')
        if not os.path.isdir(base_path):
            print(f"Implementations folder not found at: {base_path}")
            return

        for classifier_dir in os.listdir(base_path):
            dir_path = os.path.join(base_path, classifier_dir)
            if os.path.isdir(dir_path):

                expected_file = os.path.join(dir_path, f"{classifier_dir}.py")
                if os.path.isfile(expected_file):

                    module_name = f"classifier.implementations.{classifier_dir}.{classifier_dir}"
                    try:
                        module = importlib.import_module(module_name)

                        classifier_class = getattr(module, classifier_dir)
                        self.classifiers[classifier_dir] = classifier_class
                    except Exception as e:
                        print(f"Failed to import {module_name}: {e}")
                        traceback.print_exc()

    def get_classifier(self, name):
        """Return the classifier class for the given name."""
        return self.classifiers.get(name)

    def list_classifiers(self):
        """Return a list of available classifier names."""
        return list(self.classifiers.keys())

if __name__ == "__main__":
    manager = ClassifierManager()
    available = manager.list_classifiers()
    print("Available classifiers:", available)

    for name, clf_class in manager.classifiers.items():
        print(f"\nTest classifier: {name}")
        instance = clf_class()
        try:
            instance.save()
            instance.load()
            instance._test()
        except Exception as e:
            print(f"Could not run {name} model: {e}")
