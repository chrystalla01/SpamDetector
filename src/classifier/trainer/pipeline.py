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
from util.debug import Log, Timer

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from classifier.abstract_classifier import AbstractClassifier

class AbstractTrainerPipeline(AbstractSingleton):
            
    def _init_hook(self, classifier : AbstractClassifier[Any], invalid_param_penalty = 10) -> None:
        # Required/universal init
        self.classifier = classifier
        self.data_db = EmbeddingsDatabaseConnection()
        self.datapoint_count : int = self.data_db.get_datapoint_count()
        self.input_vector_size : int = self.data_db.get_vector_size()
        self.X_all : ntp.NDArray[np.float64]
        self.y_all : ntp.NDArray[np.int8]
        self.X_train : ntp.NDArray[np.float64]
        self.y_train : ntp.NDArray[np.int8]
        self.X_validate : ntp.NDArray[np.float64]
        self.y_validate : ntp.NDArray[np.int8]
        self.classifier : AbstractClassifier[Any]
        self.search_space : List[Any] = []
        self.log_optimizer_every_n_steps = 5
        self.o_invalid_param_penalty : float = invalid_param_penalty
        Log().info("Setup base training pipeline", self)
    
    
    def pipeline_init_hook(self) -> None:
        pass
    
    @abstractmethod
    def optimize(self) -> List[Any]:
        pass


    def optimizer_objective(self, params : List[Any]) -> float:
        """_summary_

        Args:
            params (List[Any]): the list of classifier hyperparameters which will be used 

        Returns:
            float: optimizer objective value as (negative) float
        """
        try:
            # Convert to dictionary for ease of use in the classifiers
            param_dict: dict[str, Any] = self._params_list_to_dict(params)
            
            # Get custom penalty for invalid hyperparameter combinations
            hook_penalty: float | None = self.classifier._optimizer_hook(param_dict)
            if hook_penalty != None:
                return -hook_penalty
            
            # Update hyperparams
            self.classifier.update_hyperparameters(param_dict)
            
            # Fit on new params
            self.classifier.fit(self.X_train, self.y_train)
            return -self.classifier.score(self.X_validate, self.y_validate)
        except ValueError:
            Log().warning(f"Invalid hyperparameters {params}, will be ignored.", self)
            return -self.o_invalid_param_penalty # Returns default penalty of -10 if c
        except:
            Log().warning(f"Miscallenious exception when training classifier ", self)
            return -self.o_invalid_param_penalty
        
        
    def _params_list_to_dict(self, params_list : List[Any]) -> dict[str, Any]:
        # Convert to dictionary for ease of use in the classifiers
        param_names: List[str] = [space.name for space in self.search_space]
        return  dict(zip(param_names, params_list))
    
    
    def train(self) -> None:
        """Main pipeline
        """
        
        # Classifier not provided
        if self.classifier == None:
            Log().error("Classifier not provided ", self)
            return None
        
        self.search_space = self.classifier.get_hyperparameter_space()
        
        # If search space not provided
        if self.search_space == []:
            Log().error("Hyperparameter search space not provided. Use 'register_search_space(dict[Any, Any])')", self)
            return None
            
        # Process training data
        timer = Timer()  
        timer.start("Data loading")
        self.load_training_data()
        self.train_test_split()
        timer.stop()
        
        # Call optimizer
        timer.start("Optimizer")
        optimal_params = self.optimize()
        timer.stop()
        Log().info(f"Found ideal hyperparameters for [{self.classifier.__class__.__name__}] : {optimal_params}", source=self)
        
        # If optimal parameters were found correctly
        if optimal_params != []:
            self.final_train(optimal_params)
            timer.start("Predict on all data")
            self.predict_on_all()
            timer.stop()
            Log().info("Finished training pipeline", self)
        else:
            Log().error("Ideal hyperparameters were not found correctly. Final training and predictions on all available data will not run.", self)
        
        
    def load_training_data(self) -> None:
        self.X_all, self.y_all_str = self.data_db.get_all_vectors_labels()
        label_map = {'ham': 0, 'spam': 1}
        self.y_all = np.array([label_map[label] for label in self.y_all_str])
        
    def train_test_split(self) -> None:
        self.X_train, self.X_validate, self.y_train, self.y_validate = train_test_split(
            self.X_all, self.y_all, random_state=99, shuffle=True, train_size=0.8
        )
    
    def final_train(self, final_hyperparameters : List[Any]) -> None:
        self.classifier.update_hyperparameters(self._params_list_to_dict(final_hyperparameters))
        self.classifier.fit(self.X_train, self.y_train)
        # self.classifier.score(self.X_validate, self.y_validate)
        
    def predict_on_all(self) -> None:
        self.classifier.clear_previous_prediction_info()
        
        for x, y in zip(self.X_all, self.y_all):
            result : bool = self.classifier.predict(x.reshape(1, -1))
            self.classifier.add_prediction_info("Spam" if result else "Ham", "Spam" if y == 1 else "Ham")
            
    def optimizer_callback(self, res : OptimizeResult) -> None:
        try:
            if res.nit % self.log_optimizer_every_n_steps == 0:
                Log().info(f"Optimizer current parameters : {res.x}; Classifier best score : {res.fun}", self)
        except AttributeError:
            #Log().warning("Optimizer result attribute error")
            h = 4
            
        
            
from skopt import gp_minimize

class BayesianTrainerPipeline(AbstractTrainerPipeline):
    """Default training pipeline, passing in vectors to the classifier and running Bayesian optimization

    Args:
        AbstractTrainerPipeline (_type_): _description_
    """
    
    def _init_hook(self, classifier : AbstractClassifier[Any], invalid_param_penalty=10, n_calls = 30, n_jobs=6) -> None:
        super()._init_hook(classifier, invalid_param_penalty)
        self.o_random_state = 99
        self.o_n_calls = n_calls
        self.o_callback = self.optimizer_callback
        self.o_n_jobs = n_jobs

    def optimize(self) -> List[Any]:
        result: OptimizeResult | None = gp_minimize(self.optimizer_objective, self.search_space, n_calls=300, random_state=99, callback=self.o_callback, n_jobs=6)
        if result != None:
            Log().info(f"Highest optimizer run score for [{self.classifier.__class__.__name__}] : {-result.fun}", self)
            return result.x
        else:
            return []