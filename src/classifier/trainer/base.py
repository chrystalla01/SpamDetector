from abc import ABC, abstractmethod
from typing import Any, Dict, List
import warnings

import numpy as np
from numpy import floating, int_
import numpy.typing as ntp
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
import skopt


from src.database.metaclassifier_features_db_connection import MetaclassifierFeaturesDatabaseConnection
from src.classifier.base import AbstractClassifier
from src.classifier.classifier_manager import ClassifierManager
from src.database.data_split_database_connection import DataSplitDatabaseConnection
from src.util.debug import Log, Timer
from src.vectorizer.vectorizers import CountVectorizer, TfidfNgramVectorizer
import gc
from sklearn.utils.estimator_checks import check_estimator

class AbstractPipeline(ABC):
    
    def __init__(self) -> None:
        self.classifier: AbstractClassifier[Any] = getattr(self, 'classifier')
        super().__init__()
    
    
    def train(self) -> None:
        
        if self.classifier == None:
            Log().error("Classifier not provided ", self)
            return
        
        # First, check if passed classifier is estimator
        # try: 
        #     with warnings.catch_warnings(record=True) as caught_warnings:
        #         check_estimator(self.classifier)
        #         
        #         for warn in caught_warnings:
        #             if issubclass(warn.category, UserWarning):
        #                 Log().warning(f"[check_estimator] : {warn.message}", self)
        #                 
        #         Log().info("Classifier successfully passed scikit-learn estimator check", self)
        #         
        # except Exception as e:
        #     Log().error(f"Passed in classifier fails scikit-learn estimator test, training won't continue: {e.with_traceback}")
        #     return

        data_loader= getattr(self, "_load_data")
        data_loader()
        
        self.classifier.set_data_type(getattr(self, "pipeline_data_type_"))
        
        # Call custom training logic hook
        Log().info("Calling custom training hook...", self)
        self._train()
        
        # Test classifier
        Log().info(f"Final test score: {self.classifier.score(getattr(self, 'X_test'), getattr(self, 'y_test'))} with params : {self.classifier.get_params()}", self)
        
        # Predict on all and save performance into db
        timer = Timer()
        timer.start("Predict on all")
        self._predict_on_all()
        timer.stop()
        
        # Pickle classifier and exit
        self.classifier.save()
        Log().info("Finished training pipeline", self)
        
        # TODO add a check here to load from pickle, and check if everything matches from loaded state, then exit
    
    @abstractmethod
    def _train(self) -> None:
        """Do any custom training logic - like an optimizer or skip optimizer entirely
        """
        pass
    
    def _predict_on_all(self) -> None:
        Log().info("Gathering and writing classifier performance data...", self)
        # Drops existing table
        self.classifier.clear_previous_prediction_info()
        
        X_all, y_all = getattr(self, "X_all"), getattr(self, "y_all")
        
        # Predict for each datapoint ant write to database (maintains original data order from embedding db)
        for x, y in zip(X_all, y_all):
            # Skip reshape if x is a string (raw email)
            if isinstance(x, str):
                result = self.classifier.predict([x])
            else:
                x = x.reshape(1, -1)
                result = self.classifier.predict(x)
            self.classifier.add_prediction_info(True if result[0] == 1 else False, True if y == 1 else False)

        
class AbstractDataLoader(ABC):
    
    def __init__(self) -> None:
        self._data_db = DataSplitDatabaseConnection()
        self._metavoter_db = MetaclassifierFeaturesDatabaseConnection()
        super().__init__()
        
    @abstractmethod
    def _load_data(self):
        pass
    
    #def _train_validate_test_split(self, X : ntp.NDArray[Any], y : ntp.NDArray[Any]) -> tuple[np.ndarray[Any], np.ndarray[Any]]:
    #    
    #    # Train-test split
    #    X_train, X_test, y_train, y_test = train_test_split(
    #        self.X_all, self.y_all, random_state=99, shuffle=True, train_size=0.8
    #    )
    #    
    #    # Split train data from previous split into train-validate sets
    #    X_train, self.X_validate, self.y_train, self.y_validate = train_test_split(
    #        X_train, self.y_train, random_state = 99, shuffle=True, train_size=0.8
    #    )
        
    def _train_test_split(self, X : List[Any] | np.ndarray | csr_matrix, y : List[Any] | np.ndarray) -> tuple[Any, Any, Any, Any]:
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, random_state=99, shuffle=True, train_size=0.8
        )
        return X_train, X_test, y_train, y_test
        
class MetavoterDataMixin(AbstractDataLoader):
    
    def __init__(self) -> None:
        self.pipeline_data_type_ = "MetavoterFeatureVector"
        super().__init__()
        
    def _load_data(self):
        Log().info("Loading data...", self)
        timer = Timer()
        timer.start("Data loading")
        self.X_all, self.y_all = self._metavoter_db.get_all_feature_vectors_labels()
        self.X_train, self.X_test, self.y_train, self.y_test = self._train_test_split(self.X_all, self.y_all)
        
        # Convert to dense numpy arrays
        self.X_all = np.asarray(self.X_all)
        self.X_train = np.asarray(self.X_train)
        self.X_test = np.asarray(self.X_test)
        
        self.y_all = np.asarray(self.y_all)
        self.y_train = np.asarray(self.y_train)
        self.y_test = np.asarray(self.y_test)
        
        gc.collect()
        
        timer.stop()
        
class SbertVectorOneClassDataMixin(AbstractDataLoader):
    
    def __init__(self) -> None:
        self.pipeline_data_type_ = "SBERTVector"
        super().__init__()
        
    def _load_data(self):
        Log().info("Loading data...", self)
        timer = Timer()  
        timer.start("Data loading")
        self.X_all, self.y_all = self._data_db._get_oneclass_vectors_labels_from_table()
        self.X_train, self.X_test, self.y_train, self.y_test = self._train_test_split(self.X_all, self.y_all)
        
        # Convert to dense numpy arrays
        self.X_all = np.asarray(self.X_all)
        self.X_train = np.asarray(self.X_train)
        self.X_test = np.asarray(self.X_test)
        
        self.y_all = np.asarray(self.y_all)
        self.y_train = np.asarray(self.y_train)
        self.y_test = np.asarray(self.y_test)
        
        gc.collect()
        
        timer.stop()
        
class SbertVectorDataMixin(AbstractDataLoader):
    
    def __init__(self) -> None:
        self.pipeline_data_type_ = "SBERTVector"
        super().__init__()

    def _load_data(self):
        Log().info("Loading data...", self)
        timer = Timer()  
        timer.start("Data loading")
        self.X_all, self.y_all = self._data_db.get_classifier_pool_vectors_labels()
        self.X_train, self.X_test, self.y_train, self.y_test = self._train_test_split(self.X_all, self.y_all)
        
        # Convert to dense numpy arrays
        self.X_all = np.asarray(self.X_all)
        self.X_train = np.asarray(self.X_train)
        self.X_test = np.asarray(self.X_test)
        
        self.y_all = np.asarray(self.y_all)
        self.y_train = np.asarray(self.y_train)
        self.y_test = np.asarray(self.y_test)
        
        gc.collect()
        
        timer.stop()

class TextDataMixin(AbstractDataLoader):
    
    def __init__(self) -> None:
        self.pipeline_data_type_ = "RawText"
        super().__init__()
        
    def _load_data(self):
        Log().info("Loading data...", self)
        timer = Timer()  
        timer.start("Data loading")
        self.X_all, self.y_all = self._data_db.get_classifier_pool_strings_labels()
        self.X_train, self.X_test, self.y_train, self.y_test = self._train_test_split(self.X_all, self.y_all)

        # Convert to dense numpy arrays
        self.X_all = np.asarray(self.X_all, dtype=object)
        self.X_train = np.asarray(self.X_train, dtype=object)
        self.X_test = np.asarray(self.X_test, dtype=object)

        self.y_all = np.asarray(self.y_all)
        self.y_train = np.asarray(self.y_train)
        self.y_test = np.asarray(self.y_test)
        #Log().info(f"X data preview: {self.X_all[:1]}")
        #Log().info(f"y data preview: {self.y_all[:1]}")
        timer.stop()
        
        
class CountVectorDataMixin(AbstractDataLoader):
    def __init__(self) -> None:
        self.pipeline_data_type_ = "CountVector"
        super().__init__()
        
    def _load_data(self):
        Log().info("Loading data...", self)
        timer = Timer()  
        timer.start("Data loading")
        
        # Get strings temporarily
        self.X_all, self.y_all = self._data_db.get_classifier_pool_count_vectors_labels()
        
        self.X_train, self.X_test, self.y_train, self.y_test = self._train_test_split(self.X_all, self.y_all)
        
        #self.X_all = csr_matrix(self.X_all)
        self.X_train = csr_matrix(self.X_train)
        self.X_test = csr_matrix(self.X_test)
        
        self.y_all = np.asarray(self.y_all)
        self.y_train = np.asarray(self.y_train)
        self.y_test = np.asarray(self.y_test)
        
        gc.collect()
        
        timer.stop()
        
        
class TFIDFVectorDataMixin(AbstractDataLoader):
    
    def __init__(self) -> None:
        self.pipeline_data_type_ = "TFIDFVector"
        super().__init__()
    
    def _load_data(self):
        Log().info("Loading data...", self)
        timer = Timer()  
        timer.start("Data loading")
        
        # Get strings temporarily
        X_all_str, self.y_all = self._data_db.get_classifier_pool_strings_labels()
        
        self.X_all = CountVectorizer().vectorize(X_all_str)
        
        # Clear strings
        del X_all_str
        
        self.X_train, self.X_test, self.y_train, self.y_test = self._train_test_split(self.X_all, self.y_all)

        self.X_all = np.asarray(self.X_all)
        self.X_train = np.asarray(self.X_train)
        self.X_test = np.asarray(self.X_test)
        
        self.y_all = np.asarray(self.y_all)
        self.y_train = np.asarray(self.y_train)
        self.y_test = np.asarray(self.y_test)
        
        gc.collect()
        
        timer.stop()
    
        

class OptimizerMixin(ABC):
    
    def __init__(self) -> None:
        self._invalid_param_penalty = getattr(self, '_o_invalid_param_penalty')
        self._classifier : AbstractClassifier[Any] = getattr(self, "classifier")
        self._search_space : List[Any] = getattr(self, "_o_hyperparameter_space")
        self._param_keys : List[str] = [_space.name for _space in self._search_space]
        super().__init__()
    
    @abstractmethod
    def optimize(self) -> List[Any] | Dict[str, Any]:
        """The method implementing a specific optimizer

        Returns:
            List[Any]: optimal parameter list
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
            param_dict: dict[str, Any] = _params_list_to_dict(self._param_keys, params)
            
            
            # Get custom penalty for invalid hyperparameter combinations
            hook_penalty: float | None = self._classifier._optimizer(param_dict)
            
            if hook_penalty != None:
                return -hook_penalty
            
            # Update hyperparams
            self._classifier.set_params(**param_dict)
            
            # Do cross validation
            scores: floating[Any] = self._cross_val_score(
                classifier=self._classifier,
                X=getattr(self, "X_train"),
                y=getattr(self, "y_train"),
                cv=5
            )
            mean_score = scores.mean() # Get mean of cross-validation scores
            
            return -mean_score  # Minimize the negative accuracy
        
        except ValueError:
            Log().warning(f"Invalid hyperparameters {params}, will be ignored.", self)
            return -self._invalid_param_penalty # Returns default penalty of -10 if c
        except Exception as e:
            Log().warning(f"Miscallenious exception when training classifier : {e}", self)
            return -self._invalid_param_penalty
        finally:
            pass


    def _cross_val_score(self, classifier : AbstractClassifier[Any], X, y, cv=5) -> floating[Any]:
        if cv < 2:
            Log().error("Cross validation folds should be at least 2.")
            return np.mean([self._invalid_param_penalty])
        
        kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=99)
        scores = []
        
        for train_idx, val_idx in kf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
    
            model = classifier
            try:
                model.set_params(**classifier.get_params())
            except:
                return np.mean([self._invalid_param_penalty])
            
            try:
                model.fit(X_train, y_train)
                score = model.score(X_val, y_val)
                scores.append(score)
            except Exception as e:
                Log().warning(f"[CV] Skipped fold due to error: {e}", self)
                return np.mean([self._invalid_param_penalty])
            
        mean_score = np.mean(scores)

        Log().info(f"Current [{self._classifier.__class__.__name__}] cross validation score: {mean_score}; Folds : {scores}", self)
        return mean_score
    
class OptimizerPipelineMixin(AbstractPipeline, OptimizerMixin):
    
    def __init__(self) -> None:
        super().__init__()
    
    def _final_train(self, final_hyperparameters : List[Any] | Dict[str, Any]) -> None:
        _final_params_dict : Dict[str, Any]
        if isinstance(final_hyperparameters, Dict): # Check if passed in parameters are already a dictionary (coming from GridSearchCV for example)
            _final_params_dict = final_hyperparameters
            self.classifier.set_params(**final_hyperparameters) 
        else:
            _final_params_dict = _params_list_to_dict(getattr(self, "_param_keys"), final_hyperparameters)
            self.classifier.set_params(**_final_params_dict)
        
        self.classifier.fit(getattr(self, "X_train"), getattr(self, "y_train"))
        
    # Force method inherited from OptimizerMixin onto class implementing this mixin
    @abstractmethod
    def optimize(self) -> List[Any] | Dict[str, Any]:
        pass
    
    def _train(self) -> None:
        # Optimize
        timer = Timer()
        timer.start("Optimizer")
        ideal_params: List[Any] | Dict[str, Any] = self.optimize()
        timer.stop()
        
        if ideal_params is []:
            raise ValueError("Invalid value received after optimization: optimal hyperparameter list is empty")
        
        # Do final training with best params
        self._final_train(ideal_params)
        
        # Will predict on all outside of hook
    

def _params_list_to_dict(keys : List[str], params_list : List[Any]) -> dict[str, Any]:
    # Convert to dictionary for compliance with scikit learn estimator API
    return dict(zip(keys, params_list))

def skopt_space_to_param_grid(skopt_space: List[Any], n_samples: int = 5) -> Dict[str, List[Any]]:
    """
    Converts a skopt-style hyperparameter space into a param_grid for GridSearchCV.
    
    Args:
        skopt_space: List of skopt.space.Real, Integer, or Categorical dimensions.
        n_samples: Number of discrete values to generate for Real/Integer dimensions (since the dictionary cannot accept ranges like skopt's space)

    Returns:
        Dictionary suitable for use as param_grid in GridSearchCV (or other optimizers)
    """
    param_grid = {}

    for dim in skopt_space:
        name = dim.name
        if isinstance(dim, skopt.space.Real):
            values = np.linspace(dim.low, dim.high, n_samples)
            if dim.prior == 'log-uniform':
                values = np.logspace(np.log10(dim.low), np.log10(dim.high), n_samples)
            param_grid[name] = list(map(float, values))
        
        elif isinstance(dim, skopt.space.Integer):
            values = np.linspace(dim.low, dim.high, n_samples, dtype=int)
            param_grid[name] = list(sorted(set(values)))  # remove duplicates if low == high

        elif isinstance(dim, skopt.space.Categorical):
            param_grid[name] = list(dim.categories)
            
        # TODO add boolean handling
        
        else:
            raise ValueError(f"Unsupported skopt space type: {type(dim)}")

    return param_grid