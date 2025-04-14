from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray
from numpy import int_, float64
import pickle
import os
import sys

from sklearn.base import BaseEstimator, ClassifierMixin
from src.database.classifier_performance_db_connection import ClassifierPerformanceDatabaseConnection

from typing import Any, Dict, List, Self, TypeVar, Generic

from src.util.debug import Log

T = TypeVar('T', bound='AbstractClassifier')

class AbstractClassifier(ABC, BaseEstimator, Generic[T]):
    
    def __new__(cls, *args, **kwargs) -> Self:
        instance = super(AbstractClassifier, cls).__new__(cls)
        return instance
    
    def __init__(self, *args, **kwargs) -> None:
        BaseEstimator.__init__(self)
        
        # Get the actual folder of the subclass and create the dir there
        module_file = sys.modules[self.__class__.__module__].__file__
        if module_file is not None:
            # Get the workspace root (go up from src/classifier/abstract_classifier.py to src)
            workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            # Get the relative path of the module from workspace root
            module_path = os.path.relpath(module_file, workspace_root)
            # Get the directory containing the module
            concrete_dir = os.path.dirname(module_path)
            
            # Create data directory if it doesn't exist
            data_dir = os.path.join(workspace_root, concrete_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            
            self.serialized_file_path = os.path.join(data_dir, f"{self.__class__.__name__}.pkl")
            self.performance_database_path = data_dir
            self.performance_database_connection = ClassifierPerformanceDatabaseConnection(self.performance_database_path, self.__class__.__name__ + "_perf")
        else:
            raise ValueError(f"Module file not found for the class : {self.__class__.__name__}" )

        self.hyperparameter_space : List[Any] = []
        self.current_hyperparams = {}
        self.classes_ = np.array([0, 1]) # needed for scikit-learn compatibility (used by DESlib)
        self._init_hook(*args, **kwargs)
        #self.file_path = os.path.join(concrete_dir, "data", f"{self.__class__.__name__}.pkl")

    @abstractmethod
    def _init_hook(self, *args : Any, **kwargs : Any) -> None:
        pass

    @abstractmethod
    def predict(self, x : NDArray[Any]) -> NDArray[int_]:
        """Predicts a class label for an array of input data

        Args:
            x (NDArray[Any]): list of datapoints to predict on

        Returns:
            NDArray[int_]: array with 
        """
        pass
    
    @abstractmethod
    def predict_proba(self, x : NDArray[Any]) -> NDArray[float64]:
        """Predicts the probabilities of each given datapoint belonging to the available classes

        Args:
            x (NDArray[Any]): 

        Returns:
            NDArray[float64]: _description_
        """
        pass
    
    @abstractmethod
    def fit(self, X : NDArray[Any], y : NDArray[Any]) -> T:
        """Method to train the classifier on passed in data and labels
        
        Args:
            X (NDArray[Any]): array of training data (email vectors)
            y (NDArray[Any]): array of training data labels (true (spam) and false (ham) values) 
            
        Returns:
            Trained instance of this concrete classifier
        """
        pass
    
    @abstractmethod
    def score(self, X : NDArray[Any], y : NDArray[Any]) -> float:
        """Scores (or tests) a classifier on passed in labeled data and returns a score based on classifier performance metrics

        Args:
            X (np.ndarray): array of data to score/test on
            y (np.ndarray): array of labels to score/test on

        Returns:
            float: classification score as float
        """
        pass
    
    @abstractmethod
    def update_hyperparameters(self, hyperparameters : dict[str, Any]) -> None:
        """Upates the underlying classifiers hyperparameters however the underlying model allows. The model should also be 

        Args:
            hyperparameters (List[Any]): dictionary of hyperparameters where the keys correspond to the 'name' parameter in the search space definition.
        """
        pass
    
    @abstractmethod
    def get_hyperparameters(self) -> dict[str, Any]:
        """Gets the current hyperparameters if the underlying classifier
        """
        pass
    
    
    @abstractmethod
    def _optimizer_hook(self, hyperparameters : dict[str, Any]) -> float | None:
        """Classifier specific optimizer hook, which can implement custom penalties for invalid hyperparameter combinations

        Args:
            dict (str, Any): 

        Returns:
            float: penalty to apply, in range (0:pos inf]. Lower number -> higher penalty
        """
        pass
    
    def get_hyperparameter_space(self) -> List[Any]:
        return self.hyperparameter_space
    
    def _test(self):
        Log().info(self.__class__.__name__, self)
        Log().info(str(self.current_hyperparams), self)

    def load(self) -> T | None:
        with open(self.serialized_file_path, 'rb') as f:
            classifier_instance = pickle.load(f)
        return classifier_instance
    
    def save(self) -> bool:
        os.makedirs(os.path.dirname(self.serialized_file_path), exist_ok=True)
        with open(self.serialized_file_path, 'wb') as f:
            pickle.dump(self, f)
        return True
            
    def add_prediction_info(self, predicted_label : bool, actual_label : bool) -> None:
        self.performance_database_connection.add_prediction_info(predicted_label, actual_label, True if predicted_label == actual_label else False)
        
    def clear_previous_prediction_info(self) -> None:
        self.performance_database_connection.clear_previous_prediction_info()

    def __getstate__(self):
        state = self.__dict__.copy()
        # Remove non-pickleable objects from the state dictionary.
        if 'performance_database_connection' in state:
            del state['performance_database_connection']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Re-initialize the performance database connection after unpickling.
        self.performance_database_connection = ClassifierPerformanceDatabaseConnection(
            self.performance_database_path,
            self.__class__.__name__ + "_perf"
        )
        
    def get_prediction_tuples(self) -> List[Any]:
        id_and_predicts: List[Any] = self.performance_database_connection.get_datapointID_and_prediction()
        return id_and_predicts