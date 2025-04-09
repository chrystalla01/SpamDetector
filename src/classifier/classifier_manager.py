import os
import importlib
import traceback
import pickle
from typing import Any, Dict, List
#from src.classifier.implementations.LogisticRegression.logistic_regression import LogisticRegression
from src.classifier.abstract_classifier import AbstractClassifier
from src.common.abstract_singleton import AbstractSingleton
from src.util.debug import Log

class ClassifierManager(AbstractSingleton):
    """
    Automatically discovers and loads classifiers from the implementations folder.
    Structure for each classifier:

    classifier/
        implementations/
            <ClassifierName>/
                <ClassifierName>.py
    """        
        
    def _init_hook(self, *args, **kwargs) -> None:
        self.classifiers: Dict[str, Any] = {}
        self._load_classifiers()

    def _load_classifiers(self) -> None:
        base_path = os.path.join(os.path.dirname(__file__), 'implementations')
        if not os.path.isdir(base_path):
            Log().error(f"Implementations folder not found at: {base_path}")
            return

        for classifier_dir in os.listdir(base_path):
            dir_path = os.path.join(base_path, classifier_dir)
            if os.path.isdir(dir_path):

                expected_file = os.path.join(dir_path, f"{classifier_dir}.py")
                if os.path.isfile(expected_file):

                    module_name = f"src.classifier.implementations.{classifier_dir}.{classifier_dir}"
                    try:
                        module = importlib.import_module(module_name)

                        classifier_class: 'AbstractClassifier[Any]' = getattr(module, classifier_dir)
                        classifier_instance: 'AbstractClassifier[Any]' = classifier_class()
                        self.classifiers[classifier_dir] = classifier_instance
                    except Exception as e:
                        print(f"Failed to import {module_name}: {e}")
                        traceback.print_exc()

    def pickle_classifier(self, classifier : 'AbstractClassifier[Any]'):
        os.makedirs(os.path.dirname(classifier.serialized_file_path), exist_ok=True)
        with open(classifier.serialized_file_path, 'wb') as f:
            pickle.dump(classifier, f)
    
    def unpickle_classifier(self, classifier : 'AbstractClassifier[Any]') -> 'AbstractClassifier[Any]':
        with open(classifier.serialized_file_path, 'rb') as f:
            classifier_instance = pickle.load(f)
        return classifier_instance

    def get_classifier(self, name):
        """Return the classifier class for the given name."""
        return self.classifiers.get(name)

    def list_classifiers(self):
        """Return a list of available classifier names."""
        return list(self.classifiers.keys())
    
    def get_all_classifiers(self) -> Dict[str, 'AbstractClassifier[Any]']:
        #result: dict = {"LogisticRegression": LogisticRegression()}
        result : dict = {}
        return result
