from abc import abstractmethod
from typing import Any, Callable, List

from scipy.optimize import OptimizeResult
from sklearn.model_selection import StratifiedKFold, train_test_split
from src.classifier.classifier_manager import ClassifierManager
from src.classifier.abstract_classifier import AbstractClassifier
from src.common.abstract_singleton import AbstractSingleton
import numpy as np
import numpy.typing as ntp
from numpy.typing import NDArray
from numpy import floating, int_
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.util.debug import Log, Timer

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.classifier.abstract_classifier import AbstractClassifier

class AbstractTrainerPipeline(AbstractSingleton):
            
    def _init_hook(self, classifier : AbstractClassifier[Any], invalid_param_penalty = 0.3) -> None:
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
        self.X_test : ntp.NDArray[np.float64]
        self.y_test : ntp.NDArray[np.int8]
        self.classifier : AbstractClassifier[Any]
        self.search_space : List[Any] | None = []
        self.log_optimizer_every_n_steps = 5
        self.o_invalid_param_penalty : float = invalid_param_penalty
        
        # Process training data
        timer = Timer()  
        timer.start("Data loading")
        self._load_training_data()
        self._train_test_split()
        timer.stop()
        
        #Log().info(f"X_all preview : {self.X_all[:5]}")
        #Log().info(f"y_all preview : {self.y_all[:5]}")
        
        Log().info("Setup base training pipeline", self)
        
        
    
    @abstractmethod
    def optimize(self) -> List[Any]:
        """Function to call an optimizer implementation

        Returns:
            List[Any]: list of found optimal hyperparameters for a classifier
        """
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
            self.classifier.set_params(**param_dict)
            
            # Fit on new params
            #self.classifier.fit(self.X_train, self.y_train)
            
            # Do cross validation
            scores: floating[Any] = self._cross_val_score(
                classifier=self.classifier,
                X=self.X_train,
                y=self.y_train,
                cv=5,  # e.g., 5-fold CV
                scoring=''
            )

            mean_score = scores.mean()
            
            return -mean_score  # Minimize the negative accuracy
            
            #return -self.classifier.score(self.X_validate, self.y_validate)
        except ValueError:
            Log().warning(f"Invalid hyperparameters {params}, will be ignored.", self)
            return -self.o_invalid_param_penalty # Returns default penalty of -10 if c
        except Exception as e:
            Log().warning(f"Miscallenious exception when training classifier : {e}", self)
            return -self.o_invalid_param_penalty
    
    
    def _cross_val_score(self, classifier : AbstractClassifier[Any], X, y, cv=5, scoring=None) -> floating[Any]:
        if cv < 2:
            Log().error("Cross validation folds should be at least 2.")
            return np.mean([self.o_invalid_param_penalty])
        
        kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=99)
        scores = []
    
        for train_idx, val_idx in kf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
    
            model = classifier.__class__()
            try:
                model.set_params(**classifier.get_params())
            except:
                return np.mean([self.o_invalid_param_penalty])
            
            try:
                model.fit(X_train, y_train)
                score = model.score(X_val, y_val)
                scores.append(score)
            except Exception as e:
                Log().warning(f"[CV] Skipped fold due to error: {e}", self)
                return np.mean([self.o_invalid_param_penalty])
        
        mean_score = np.mean(scores)

        Log().info(f"Current [{self.classifier.__class__.__name__}] cross validation score: {mean_score}; Folds : {scores}", self)
        return mean_score
            
    def _params_list_to_dict(self, params_list : List[Any]) -> dict[str, Any]:
        # Convert to dictionary for ease of use in the classifiers
        if self.search_space is not None:
            param_names: List[str] = [space.name for space in self.search_space]
            return  dict(zip(param_names, params_list))
        else :
            Log().debug("Search space is none; Can't retrieve search space parameter names for convertion to dictionary", self)
            return {}
    
    
    def train(self) -> None:
        """Main pipeline
        """
        
        # Classifier not provided
        if self.classifier == None:
            Log().error("Classifier not provided ", self)
            return None
        
        self.search_space = self.classifier.hyperparameter_space
        
        # If search space not provided
        if self.search_space == []:
            Log().error("Hyperparameter search space not provided. Add necessary search space assignment to ", self)
            return None
        
        # Call optimizer
        timer = Timer()
        timer.start("Optimizer")
        optimal_params = self.optimize()
        timer.stop()
        Log().info(f"Found ideal hyperparameters for [{self.classifier.__class__.__name__}] : {optimal_params}", source=self)
        
        # If optimal parameters were found correctly
        if optimal_params != []:
            self._final_train(optimal_params)
            Log().info(f"Score after final training: {self.classifier.score(self.X_test, self.y_test)}")
            timer.start("Predict on all data")
            self._predict_on_all()
            timer.stop()
            Log().info("Finished training pipeline", self)
            ClassifierManager().pickle_classifier(self.classifier)
            #self.classifier.save()
            Log().info("Saved classifier model", self)
        else:
            Log().error("Ideal hyperparameters were not found correctly. Final training and predictions on all available data will not run.", self)

    def _load_training_data(self) -> None:
        self.X_all, self.y_all = self.data_db.get_all_vectors_labels()
        
    def _train_validate_test_split(self) -> None:
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_all, self.y_all, random_state=99, shuffle=True, train_size=0.8
        )
        
        # Split train data from previous split into train-validate sets
        self.X_train, self.X_validate, self.y_train, self.y_validate = train_test_split(
            self.X_train, self.y_train, random_state = 99, shuffle=True, train_size=0.8
        )
        
    def _train_test_split(self) -> None:
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_all, self.y_all, random_state=99, shuffle=True, train_size=0.8
        )
    
    def _final_train(self, final_hyperparameters : List[Any]) -> None:
        self.classifier.set_params(**self._params_list_to_dict(final_hyperparameters))
        self.classifier.fit(self.X_train, self.y_train)
        # self.classifier.score(self.X_validate, self.y_validate)
        
    def _predict_on_all(self) -> None:
        self.classifier.clear_previous_prediction_info()
        
        for x, y in zip(self.X_all, self.y_all):
            x = x.reshape(1, -1)
            result : NDArray[int_] = self.classifier.predict(x)
            self.classifier.add_prediction_info(True if result[[0]] == 1 else False, True if y == 1 else False)
            #Log().info(f"Added: predicted {result[[0]]}, actual {y}")
            
    def optimizer_callback(self, res : OptimizeResult) -> None:
        try:
            if res.nit % self.log_optimizer_every_n_steps == 0:
                Log().info(f"Optimizer current parameters : {res.x}; Classifier best score : {res.fun}", self)
        except AttributeError:
            #Log().warning("Optimizer result attribute error")
            pass
            
        
            
from skopt import gp_minimize

class BayesianTrainerPipeline(AbstractTrainerPipeline):
    """Default training pipeline, passing in vectors to the classifier and running Bayesian optimization

    Args:
        AbstractTrainerPipeline (_type_): _description_
    """
    
    def _init_hook(self, classifier : AbstractClassifier[Any], invalid_param_penalty = 0.3, n_calls = 10, n_jobs=6) -> None:
        super()._init_hook(classifier, invalid_param_penalty)
        self.o_random_state = 99
        self.o_n_calls = n_calls
        self.o_callback : Callable[[OptimizeResult], None] = self.optimizer_callback
        self.o_n_jobs = n_jobs
        
        if self.o_n_calls < 10:
            Log().error(f"Optimizer requires at least 10 calls, passed {self.o_n_calls}",self)
            
        
        Log().info(f"Invalid param penalty : {self.o_invalid_param_penalty}", self)
        Log().info(f"N Calls : {self.o_n_calls}", self)
        Log().info(f"N Jobs : {self.o_n_jobs}", self)

    def optimize(self) -> List[Any]:
        result: OptimizeResult | None = gp_minimize(self.optimizer_objective, self.search_space, n_calls=self.o_n_calls, random_state=99, callback=self.o_callback, n_jobs=6)
        if result != None:
            Log().info(f"Highest optimizer run score for [{self.classifier.__class__.__name__}] : {-result.fun}", self)
            return result.x
        else:
            return []