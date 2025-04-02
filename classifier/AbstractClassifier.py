
#from ClassifierAdapter import info # General info to note what is happening with the process
#from ClassifierAdapter import debug # Helpful debug info like current value states at different stages of execution; something thats 
#from ClassifierAdapter import warn # Informs that something happened that might result in the application not doing what its supposed to down the line or someting is being used in an unintended way
#from ClassifierAdapter import error # Informs of errors
#from ClassifierAdapter import output # Use instead of print() for simple messages that don't belong to any level and wont be forward to java
# from Timer import start_timer # Starts a timer
# from Timer import end_timer # 
from abc import ABC, abstractmethod
import pickle
import os

class AbstractClassifier(ABC):
    
    file_path = ''
    
    def __init__(self):
        self.file_path = "/classifier/implementations/" + self.__class__.__name__ + "/" + self.__class__.__name__ + ".pkl"
        pass
        
    def predict(email: str) -> bool:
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
    def predict(self, x) -> bool:
        pass
    

    def load(self):
        
        with open(self.file_path, 'rb') as f:
            classifier_instance = pickle.load(f)
        return classifier_instance
        
    
    def save(self):
        with open(self.file_path, 'wb') as f:
            pickle.dump(self, f)
