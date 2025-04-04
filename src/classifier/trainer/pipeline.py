from abc import abstractmethod
from typing import Any, List, Optional

from scipy.optimize._optimize import OptimizeResult
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from classifier.abstract_classifier import AbstractClassifier
from common.abstract_singleton import AbstractSingleton
import numpy as np
import numpy.typing as ntp
from database.embeddings_db_connection import EmbeddingsDatabaseConnection

class AbstractTrainerPipeline(AbstractSingleton):
    
    def _init_hook(self) -> None:
        # Required/universal init
        self.data_db = EmbeddingsDatabaseConnection()
        self.datapoint_count : int = self.data_db.get_datapoint_count()
        self.input_vector_size : int = self.data_db.get_vector_size()
        self.X_all : ntp.NDArray[np.float64]
        self.y_all : ntp.NDArray[np.int8]
        self.X_train : ntp.NDArray[np.float64]
        self.y_train : ntp.NDArray[np.float64]
        self.X_validate : ntp.NDArray[np.float64]
        self.y_validate : ntp.NDArray[np.float64]
        self.classifier : AbstractClassifier[Any]
        self.search_space : dict[Any, Any] = {}
        
        # Optional, pipeline specific init
        self.pipeline_init_hook();
    
    
    def pipeline_init_hook(self) -> None:
        pass
    
    @abstractmethod
    def optimize(self) -> List[Any]:
        pass  
    
    def register_classifier(self, classifier : 'AbstractClassifier[Any]') -> None:
        """_summary_

        Args:
            classifier (AbstractClassifier[Any]): _description_
        """
        self.classifier = classifier
    
    def register_search_space(self, hyperparameter_search_space : dict[Any, Any]) -> None:
        """_summary_

        Args:
            hyperparameter_search_space (dict[Any, Any]): _description_
        """
        self.search_space = hyperparameter_search_space


    def optimizer_objective(self, params : List[Any]) -> float:
        """_summary_

        Args:
            params (List[Any]): the list of classifier hyperparameters which will be used 

        Returns:
            float: optimizer objective value as (negative) float
        """
        
        self.classifier.update_hyperparameters(params)
        self.classifier.fit(self.X_train, self.y_train)
        return -self.classifier.score(self.X_validate, self.y_validate)
    
    
    def train(self) -> None:
        """Main pipeline
        """
        
        # Classifier not provided
        if self.classifier == None:
            print("")
        
        # 
        if self.search_space == {}:
            print("")
            
        # Process training data    
        self.load_training_data()
        self.train_test_split()
        
        # Call optimizer
        optimal_params = self.optimize()
        
        # If optimal parameters were found correctly
        if optimal_params != []:
            self.final_train(optimal_params)
            self.predict_on_all
        else:
            print()
        
        
    def load_training_data(self) -> None:
        self.X_all, y_all_str = self.data_db.get_all_vectors_labels()
        labels = y_all_str.reshape(-1, 1)
        encoder = OneHotEncoder(sparse=False)
        self.y_all = encoder.fit_transform(labels)
        
    def train_test_split(self) -> None:
        self.X_train, self.y_train, self.X_validate, self.y_validate = train_test_split(self.X_all, self.y_all, random_state=99, shuffle=True, train_size=0.8)
      
    
    def final_train(self, final_hyperparameters : List[Any]) -> None:
        self.classifier.update_hyperparameters(final_hyperparameters)
        self.classifier.fit(self.X_train, self.y_train)
        # self.classifier.score(self.X_validate, self.y_validate)
        
    def predict_on_all(self) -> None:
        for x, y in enumerate((self.X_all, self.y_all)):
            self.classifier.predict(x)
            # TODO add writing to database
            
            
from skopt import gp_minimize

class DefaultTrainerPipeline(AbstractTrainerPipeline):
    """Default training pipeline, passing in vectors to the classifier and running Bayesian optimization

    Args:
        AbstractTrainerPipeline (_type_): _description_
    """

    def optimize(self) -> List[Any]:
        result: OptimizeResult | None = gp_minimize(self.optimizer_objective, self.search_space, n_calls=30, random_state=99)
        if result != None:
            return result.x
        else:
            return []
        
        
        
        
        