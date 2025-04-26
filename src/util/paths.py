

from typing import Any
from src.common.abstract_singleton import AbstractSingleton
import os


class PathUtil(AbstractSingleton):
    
    def _init_hook(self, *args: Any, **kwargs: Any) -> None:
        self._current_dir = os.path.dirname(os.path.abspath(__file__))
        self._data_dir = os.path.join(self._current_dir, '..', '..', 'data')
        self._data_dir = os.path.normpath(self._data_dir)
        self._pickl_dir = os.path.normpath(os.path.join(self._data_dir, 'pickl'))
        super()._init_hook(*args, **kwargs)
    
    def get_data_path(self):
        return self._data_dir
    
    def _get_pickle_path(self):
        return self._pickl_dir
    
    def get_pickle_file_path(self, file_name : str) -> str:
        return os.path.normpath(os.path.join(self._pickl_dir, file_name+".pkl"))