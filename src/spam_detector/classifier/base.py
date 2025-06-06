from abc import ABC, abstractmethod
from numpy.typing import NDArray
from numpy import int_, float64, ndarray
import cloudpickle
import os
import sys
from spam_detector.vectorizers import CountVectorizer

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from spam_detector.database.classifier_performance_db_connection import ClassifierPerformanceDatabaseConnection
from typing import Any, Dict, List, Self, Tuple, TypeVar, Generic

from spam_detector.util.debug import Log

T = TypeVar('T', bound='AbstractClassifier')

class AbstractClassifier(ClassifierMixin, BaseEstimator, ABC, Generic[T]):

    def __sklearn_is_fitted__(self) -> bool:
        """This method allows for a more robust check to see if the model has been fitted, if the classifier needs it

        Returns:
            bool: True if fitted, false if not
        """
        # By default just call check_is_fitted and specify attributes model
        try:
            check_is_fitted(self, ['model_', 'classes_'])
            return True
        except:
            return False
    
    def predict(self, X) -> NDArray[int_]:
        check_is_fitted(self)
        #X = self._preprocess_input(X)
        return self._predict(check_array(X, accept_sparse=False))
    
    @abstractmethod
    def _predict(self, X) -> NDArray[int_]:
        pass
    
    def predict_proba(self, X) -> NDArray[float64]:
        check_is_fitted(self)
        #X = self._preprocess_input(X)
        return self._predict_proba(check_array(X, accept_sparse=False))
    
    @abstractmethod
    def _predict_proba(self, X) -> NDArray[float64]:
        pass
    
    def fit(self, X, y) -> Self:
        """Method to train the classifier on passed in data and labels
        
        Args:
            X (NDArray[Any]): array of training data (email vectors)
            y (NDArray[Any]): array of training data labels (true (spam) and false (ham) values) 
            
        Returns:
            Self : Trained instance of this concrete classifier
        """
        # Make sure to only initialize once if fit is called multiple times
        if getattr(self, "_initialized", False) is False:
            self._fit_universal_init()
            self._fit_init()
            self._initialized = True
        
        # Necessary check to convert passed in variation of list to numpy arrays
        X, y = check_X_y(X, y, accept_sparse=False)
        
        self.n_features_in_ = X.shape[1] # self.n_features_in_ is *necessary* to assign
        
        # Discover unique class labels for DESLib
        self.classes_ = unique_labels(y)
        
        # Call fit training implementation delegated to concrete classifier
        return self._fit_train(X, y)
    
    @abstractmethod
    def _fit_init(self) -> None:
        """Function to hook into fit() calls that executes any initialization only once in a classifiers lifetime
        """
        pass
    
    @abstractmethod
    def _fit_train(self, X, y) -> Self:
        """Function to hook into fit() calls that should actuall perform any necessary training. 

        Args:
            X (NDArray[Any]): features array [n_features, n_datapoints]
            y (NDArray[Any]): labels array [n_labels]

        Returns:
            Self: fitted classifier
        """
        pass
    
    def _fit_universal_init(self) -> None:
        """Universal init required by all classifiers
        """
        self._init_db_connection()
    
    @abstractmethod
    def score(self, X, y) -> float: # type: ignore
        pass

    def set_params(self: T, **params) -> T:
        # Force-set all parameters of the wrapper
        for key, value in params.items():
            setattr(self, key, value)
        
        return self._set_params(**params)
        
    @abstractmethod
    def _set_params(self: T, **params) -> T:
        pass
    
    def get_params(self, deep: bool = True) -> Dict:
        params = super().get_params(deep=deep)
        return params
    
    @abstractmethod
    def _optimizer(self, hyperparameters : dict[str, Any]) -> float | None:
        """Classifier specific optimizer hook, which can implement custom penalties for invalid hyperparameter combinations

        Args:
            dict (str, Any): 

        Returns:
            float: penalty to apply, in range (0:pos inf]. Lower number -> higher penalty
        """
        pass
    
    def _init_db_connection(self) -> None:
        # Only setup connection if it doesnt exist
        if getattr(self, "performance_database_connection_", None) is not None:
            return
        
        # Get the subclass's module file directly
        module_file = sys.modules[self.__class__.__module__].__file__
        if module_file is not None:
            module_abs_dir = os.path.dirname(os.path.abspath(module_file))

            # Create a data/ directory right next to the subclass module
            data_dir = os.path.join(module_abs_dir, "data")
            Log().debug(f"Data dir : {data_dir}", self)
            os.makedirs(data_dir, exist_ok=True)

            self._serialized_file_path = os.path.join(data_dir, f"{self.__class__.__name__}.pkl")
            self._performance_database_path = data_dir
            #Log().debug(f"Perf. db path : {self._performance_database_path}")
            self.performance_database_connection_ = ClassifierPerformanceDatabaseConnection(
                self._performance_database_path,
                self.__class__.__name__ + "_perf"
            )
        else:
            raise ValueError(f"Module file not found for the class: {self.__class__.__name__}")
    
    def _test(self):
        Log().info(self.__class__.__name__, self)
        Log().info(f"Current attributes : {self.__dict__}", self)
        
    def load(self) -> T:
        
        #sys.modules['src'] = sys.modules['spam_detector']
        #sys.modules['src.classifier'] = sys.modules['spam_detector.classifier']
        #sys.modules['src.classifier.implementations'] = sys.modules['spam_detector.classifier.implementations']
        #sys.modules['src.classifier.implementations.ExtraTrees'] = sys.modules[self.__class__.__module__] # remove
        #sys.modules['src.classifier.base'] = sys.modules['spam_detector.classifier.base']
        #sys.modules['src.vectorizer'] = sys.modules['spam_detector.vectorizers']
        #CountVectorizer.__module__ = 'spam_detector.vectorizers.vectorizers'
        
        module_file = sys.modules[self.__class__.__module__].__file__
        if module_file is None:
            raise ValueError(f"Module file not found for the class: {self.__class__.__name__}")

        module_abs_dir = os.path.dirname(os.path.abspath(module_file))
        data_dir = os.path.join(module_abs_dir, "data")
        os.makedirs(data_dir, exist_ok=True)

        serialized_file_path = os.path.join(data_dir, f"{self.__class__.__name__}.pkl")
        Log().debug(f"Loading from : {serialized_file_path}")

        with open(serialized_file_path, 'rb') as f:
            classifier_instance = cloudpickle.load(f)
        
        #del sys.modules['src']
        #del sys.modules['src.classifier']
        #del sys.modules['src.classifier.implementations']
        #del sys.modules['src.classifier.implementations.ExtraTrees']
        #del sys.modules['src.vectorizer']
        #self.__class__.__module__ = 'spam_detector.classifier.implementations.ExtraTrees'
        #self.__module__ = 'spam_detector.classifier.implementations.ExtraTrees'
        #AbstractClassifier.__module__ = 'spam_detector.classifier.base'
        #NewAbstractClassifier = type('AbstractClassifier', AbstractClassifier.__bases__, dict(AbstractClassifier.__dict__))
        #NewAbstractClassifier.__module__ = 'spam_detector.classifier.base'
        #CountVectorizer.__module__ = 'spam_detector.vectorizers.vectorizers'
#
        #
        #try:
        #    from spam_detector.vectorizers.vectorizers import CountVectorizer as ProjectCountVectorizer
        #    ProjectCountVectorizer.__module__ = 'spam_detector.vectorizers.vectorizers'
#
        #    # Optionally patch any existing CountVectorizer instances:
        #    for attr_name, attr_value in classifier_instance.__dict__.items():
        #        if isinstance(attr_value, ProjectCountVectorizer):
        #            attr_value.__class__.__module__ = 'spam_detector.vectorizers.vectorizers'
        #except ImportError:
        #    Log().warning("Could not patch CountVectorizer — import failed.")
        #    

        # Reset paths based on current location, not old paths from pickle file
        classifier_instance._serialized_file_path = serialized_file_path
        classifier_instance._performance_database_path = data_dir
        classifier_instance.performance_database_connection_ = ClassifierPerformanceDatabaseConnection(
            data_dir,
            self.__class__.__name__ + "_perf"
        )
        
        Log().debug(f"Loaded .pkl file from : {data_dir}")

        return classifier_instance
    
    def save(self) -> bool:
        os.makedirs(os.path.dirname(self._serialized_file_path), exist_ok=True)
        with open(self._serialized_file_path, 'wb') as f:
            cloudpickle.dump(self, f)
        Log().debug(f"Saved pickle file to {self._serialized_file_path}", self)
        return True

    def add_prediction_info(self, predicted_labels, actual_labels) -> None:
        self._init_db_connection()
        self.performance_database_connection_.add_prediction_info(predicted_labels, actual_labels, [True if p == a else False for p, a in zip(predicted_labels, actual_labels)])
        
    def clear_previous_prediction_info(self) -> None:
        self._init_db_connection()
        self.performance_database_connection_.clear_previous_prediction_info()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_performance_database_path', None)
        state.pop('_serialized_file_path', None)
        state.pop('performance_database_connection_', None)
        self._get_state_hook(state)
        return state
    
    def _get_state_hook(self, state) -> None:
        """Override this method to remove non-persistent variables from the concrete classifiers instance before pickle saves it to file.
        Args:
            state (dict): dictionary of the variables of the concrete classifier instance
        """
        pass
    
    def __setstate__(self, state) -> None:
        #self._init_db_connection()
        self._set_state_hook(state)
        return super().__setstate__(state)
    
    def _set_state_hook(self, state) -> None:
        """Override this method to add custom variable initialization logic when pickle loads a classifier from a .pkl file.
        You can add it to 'self', not necessary to add it to the state dict

        Args:
            state (dict): dictionary of the state retrieved from a .pkl file
        """
        pass
    
    def set_data_type(self, data_type : str):
        if getattr(self, "data_type_", None) is None:
            self.data_type_ = data_type
            Log().info(f"Set [{self.__class__.__name__}] accepted data type to : {data_type}")
        else:
            Log().warning(f"Tried assigning [{self.__class__.__name__}] data type to {data_type} when its already been defined as : {self.data_type_}")
        
    def get_data_type(self) -> str:
        if getattr(self, "data_type_", None) is not None:
            return self.data_type_
        else:
            Log().warning(f"No accepted data type defined for [{self.__class__.__name__}], has it been trained?")
            return ""

    def get_prediction_tuples(self) -> Tuple[list[int], list[int]]:
        #self._init_db_connection()
        return self.performance_database_connection_.get_datapointID_and_prediction()
