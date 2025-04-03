from abc import ABC, abstractmethod
from typing import Generic, TypeVar, cast

T = TypeVar('T', bound='AbstractSingleton')

class AbstractSingleton(ABC, Generic[T]):
    
    # Class (not instance) variables
    _instance = None
    _initialized = False
    
    def __new__(cls) -> T:
        if cls._instance is None:
            cls._instance = super(AbstractSingleton, cls).__new__(cls)
        return cast(T, cls._instance)
    
    def __init__(self):
        if not self._initialized:
            self.init_hook()
            self._initialized = True
    
    @classmethod
    def get_instance(cls) -> T:
        """ Provides to access the singleton instance
        """
        return cast(T, cls._instance)
    
    @abstractmethod
    def init_hook(self) -> None:
        """A hook where you should initialize any instance variables
        """
        pass
