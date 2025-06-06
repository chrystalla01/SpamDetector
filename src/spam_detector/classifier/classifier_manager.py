import os
import importlib
import traceback
import pickle
import sys
from types import ModuleType
from typing import Any, Dict, List
#from spam_detector.classifier.implementations.LogisticRegression.logistic_regression import LogisticRegression
from spam_detector.classifier.base import AbstractClassifier
from spam_detector.common.abstract_singleton import AbstractSingleton
from spam_detector.util.debug import Log

from spam_detector.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
import os
import importlib
import traceback
import cloudpickle as pickle
from typing import Dict, Any

class ClassifierManager(AbstractSingleton):
    """
    Dynamically loads and manages classifier implementations.
    
    Each classifier must reside in:
        classifier/
            implementations/
                <ClassifierName>/
                    <ClassifierName>.py
    """

    def _init_hook(self, *args, **kwargs) -> None:
        self.classifier_paths: Dict[str, str] = {}    # name : module path
        self.classifiers: Dict[str, AbstractClassifier] = {}  # name : instance
        self._discover_classifiers()

    def _discover_classifiers(self) -> None:
        base_path = os.path.join(os.path.dirname(__file__), 'implementations')

        if not os.path.isdir(base_path):
            Log().error(f"Implementations folder not found at: {base_path}", self)
            return

        for classifier_name in os.listdir(base_path):
            if classifier_name == "BERT":
                continue
            elif classifier_name =="BERTClassifier":
                continue;
            # elif classifier_name == "LinkSourceAnalyzer":
            #     continue
            dir_path = os.path.join(base_path, classifier_name)
            expected_file = os.path.join(dir_path, f"{classifier_name}.py")

            if os.path.isdir(dir_path) and os.path.isfile(expected_file):
                module_path = f"spam_detector.classifier.implementations.{classifier_name}.{classifier_name}"
                self.classifier_paths[classifier_name] = module_path


    def get_classifier(self, name: str) -> AbstractClassifier:
        """
        Returns a classifier instance by name. Loads from pickle if available.
        """
        
        if name in self.classifiers:
            return self.classifiers[name]

        if name not in self.classifier_paths:
            raise ValueError(f"Classifier '{name}' not found in available classifiers.")

        try:
            module : ModuleType = importlib.import_module(self.classifier_paths[name])
            # Special case for LSTM + BERT
            if name == "LSTM":
                class_name = "LSTMClassifier"
            elif name == "BERT":
                class_name = "BertClassifier"
            elif name =="LinkSourceAnalyzer":
                class_name = "RuleBasedLinkClassifier"
            else:
                class_name = name

            classifier_cls : Any = getattr(module, class_name)


            instance = classifier_cls()
            instance._init_db_connection()

            # Load from pickle if available
            if os.path.exists(instance._serialized_file_path):
                instance : AbstractClassifier[Any] = self.unpickle_classifier(instance)
            else:
                Log().info(f"No pickle found for '{name}', using fresh instance.", self)

            self.classifiers[name] = instance
            return instance

        except Exception as e:
            Log().error(f"Failed to load classifier '{name}': {e}", self)
            traceback.print_exc()
            raise

    def get_all_classifiers(self) -> Dict[str, AbstractClassifier]:
        """
        Loads and returns all discovered classifiers.
        """
        return {name: self.get_classifier(name) for name in self.classifier_paths}

    def list_classifiers(self) -> list[str]:
        """
        Lists the names of all discovered classifiers.
        """
        return list(self.classifier_paths.keys())

    
    def pickle_classifier(self, classifier: AbstractClassifier) -> None:
        os.makedirs(os.path.dirname(classifier._serialized_file_path), exist_ok=True)
        with open(classifier._serialized_file_path, 'wb') as f:
            pickle.dump(classifier, f)
        Log().info(f"Pickled classifier: {classifier.__class__.__name__}", self)


    def unpickle_classifier(self, classifier: 'AbstractClassifier[Any]') -> 'AbstractClassifier[Any]':
        module_name = classifier.__class__.__module__
        importlib.import_module(module_name)

        with open(classifier._serialized_file_path, 'rb') as f:
            classifier_instance = pickle.load(f)
        return classifier_instance

