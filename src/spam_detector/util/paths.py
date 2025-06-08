

from typing import Any
from spam_detector.common.abstract_singleton import AbstractSingleton
import os


class PathUtil(AbstractSingleton):
    
    def _init_hook(self, *args: Any, **kwargs: Any) -> None:
        self._current_dir = os.path.dirname(os.path.abspath(__file__))
        self._data_dir = os.path.join(self._current_dir, '..', '..', '..', 'data')
        self._data_dir = os.path.normpath(self._data_dir)
        self._pickl_dir = os.path.normpath(os.path.join(self._data_dir, 'pickl'))
        self._plots_dir = os.path.normpath(os.path.join(self._data_dir, 'plots'))
        self._faiss_index_dir = os.path.normpath(os.path.join(self._data_dir, 'faiss'))
        super()._init_hook(*args, **kwargs)
    
    def get_data_path(self):
        return self._data_dir
    
    def _get_pickle_path(self):
        return self._pickl_dir
    
    def get_plots_path(self):
        return self._plots_dir
    
    def get_new_plots_dir_path(self):
        os.makedirs(self.get_plots_path(), exist_ok=True)

        existing = [
            int(name) for name in os.listdir(self.get_plots_path())
            if os.path.isdir(os.path.join(self.get_plots_path(), name)) and name.isdigit()
        ]

        next_index = max(existing, default=0) + 1
        new_dir = os.path.join(self.get_plots_path(), str(next_index))
        os.makedirs(new_dir)

        return new_dir
    
    def get_faiss_index_path(self):
        return os.path.normpath(os.path.join(self._faiss_index_dir, "dsel.index"))
    
    def get_pickle_file_path(self, file_name : str) -> str:
        return os.path.normpath(os.path.join(self._pickl_dir, file_name+".pkl"))