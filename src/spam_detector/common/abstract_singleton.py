from abc import ABC, abstractmethod
from typing import Any, Generic, Type, TypeVar, cast

T = TypeVar('T', bound='AbstractSingleton')

class AbstractSingleton(ABC, Generic[T]):
    
    def __new__(cls, *args : Any, **kwargs : Any) -> T:
        if not hasattr(cls, "_instance"):
            cls._instance = super(AbstractSingleton, cls).__new__(cls)
            cls._instance._initialized = False  
        return cast(T, cls._instance)
    
    def __init__(self, *args : Any, **kwargs : Any) -> None:
        if not getattr(self, '_initialized', False):
            self._initialized = True
            self._init_hook(*args, **kwargs)
    
    @classmethod
    def get_instance(cls : Type[T]) -> T:
        """ Provides access to the singleton instance
        """
        return cls()
    
    @abstractmethod
    def _init_hook(self, *args : Any, **kwargs : Any) -> None:
        """A hook where you should initialize any instance variables
        """
        pass
