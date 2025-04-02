from abc import ABC, abstractmethod
import pickle
import os
import sys

class AbstractClassifier(ABC):
    
    file_path = ''
    
    def __init__(self):
        # Get the actual folder of the subclass and create the dir there
        module_file = sys.modules[self.__class__.__module__].__file__
        concrete_dir = os.path.dirname(os.path.abspath(module_file))

        self.file_path = os.path.join(concrete_dir, "data", f"{self.__class__.__name__}.pkl")


    @abstractmethod
    def predict(email: str):
        """ Interface method that uses a spam classifier system to tell whether a passed in email is spam or not. Should block caller until this return the result

        Args:
            email (str): A whole email with its metadata as a string

        Returns:
            bool: true if email is spam and false if not spam
        """
        return False
    
    @abstractmethod
    def fit(self, X, y):
        """"
        X: array of training data (vector emails)
        y: target boolean classification values (true spam, false ham)
        self
        

        returns fitted classifier
        """

        pass
    
    @abstractmethod
    def predict(self, x):
        pass

    def _test(self):
        print(self.__class__.__name__)
    

    def load(self):
        
        with open(self.file_path, 'rb') as f:
            classifier_instance = pickle.load(f)
        return classifier_instance
        
    
    def save(self):
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        with open(self.file_path, 'wb') as f:
            pickle.dump(self, f)

