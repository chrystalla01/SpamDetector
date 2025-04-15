
from abc import ABC, abstractmethod
from sqlite3 import Connection
from typing import Any, Generic, List, Self, TypeVar
from numpy.typing import NDArray

from sklearn.base import BaseEstimator


T = TypeVar('T', bound='SpamClassifierMixin')

class SpamClassifierMixin(ABC, Generic[T]):
    
    def __getstate__(self) -> object:
        state = self.__dict__.copy()
        # Remove non-pickleable objects from the state dictionary.
        if 'performance_database_connection' in state:
            del state['performance_database_connection']
        return state
    
    def init_mixin(self) -> None:
        self.make_performance_db_connection()
    
    def make_performance_db_connection(self):
        pass
    
    def set_hyperparameter_space(self, param_space : List[Any]):
        self.hyperparameter_space: List[Any] = param_space
    
    def get_hyperparameter_space(self) -> List[Any]:
        return self.hyperparameter_space
    
    

    
    