from abc import ABC, abstractmethod
import numpy as np
import pickle
import os
import sys

from typing import Any, List, TypeVar, Generic

T = TypeVar('T', bound='AbstractClassifier')

class AbstractClassifier(ABC, Generic[T]):
    
    #file_path = ''
    
    def __init__(self):
        # Get the actual folder of the subclass and create the dir there
        module_file = sys.modules[self.__class__.__module__].__file__
        #concrete_dir = os.path.dirname(os.path.abspath(module_file))
        if module_file is not None:
            concrete_dir = os.path.dirname(os.path.abspath(module_file))
            self.file_path = os.path.join(concrete_dir, "data", f"{self.__class__.__name__}.pkl")
        else:
            raise ValueError("Module file not found for the class.")

        #self.file_path = os.path.join(concrete_dir, "data", f"{self.__class__.__name__}.pkl")


    @abstractmethod
    def predict(self, x) -> bool:
        """ Interface method that uses a spam classifier system to tell whether a passed in email is spam or not. Should block caller until this return the result

        Args:
            email (str): A whole email with its metadata as a string

        Returns:
            bool: true if email is spam and false if not spam
        """
        pass
    
    @abstractmethod
    def fit(self, X : np.ndarray, y : np.ndarray) -> T:
        """ Method to train the classifier on passed in data and labels
        
        Args:
            X (np.ndarray): array of training data (email vectors)
            y (np.ndarray): array of training data labels (true (spam) and false (ham) values)
            
        Returns:
            Trained instance of this concrete classifier
        
        """
        pass
    
    @abstractmethod
    def score(self, X : np.ndarray, y : np.ndarray) -> float:
        """Scores (or tests) a classifier on passed in labeled data and returns a score based on classifier performance metrics

        Args:
            X (np.ndarray): array of data to score/test on
            y (np.ndarray): array of labels to score/test on

        Returns:
            float: classification score as float
        """
        pass
    
    @abstractmethod
    def update_hyperparameters(self, hyperparameters : List[Any]) -> None:
        """Upates the underlying classifyers hyperparameters, either by remaking the classifier if needed, or calling set_params() for sklearn models

        Args:
            hyperparameters (List[Any]): list of hyperparameters. The hyperparameters will be in the same order you define the search space for your classifier for the training pipeline
        """
        pass
    
    def _test(self):
        print(self.__class__.__name__)
    

    def load(self) -> T:
        with open(self.file_path, 'rb') as f:
            classifier_instance = pickle.load(f)
        return classifier_instance
        
    
    def save(self):
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        with open(self.file_path, 'wb') as f:
            pickle.dump(self, f)