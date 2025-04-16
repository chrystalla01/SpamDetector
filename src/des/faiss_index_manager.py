import os
import numpy as np
import faiss
from sklearn.utils.validation import check_X_y
from sklearn.base import check_array
from src.util.debug import Log

class FaissIndexManager:
    def __init__(self, index_path='data/faiss_index'):
        self.index_path = index_path
        self.index = None
        
    def create_index(self, X_train):
        """
        Creates a new FAISS index and save it to disk
        
        Args:
            X_train: Training feature vectors
        """
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Validate input data
        X_train = check_array(X_train, ensure_2d=True)

        dimension = X_train.shape[0]
        index = faiss.IndexFlatL2(dimension)
        
        Log().debug(f"Training data when creating index: {X_train[:3]}")
        index.add(X_train.astype(np.float32))
        
        faiss.write_index(index, self.index_path)
        self.index = index
        
    def load_index(self):
        """
        Loads the FAISS index from disk
        
        Returns:
            faiss.Index: The loaded index
        """
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            return self.index
        else:
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}")
            
    def search(self, query, k):
        """
        Searches the index for k nearest neighbors
        
        Args:
            query: Query vector
            k: Number of neighbors to return
            
        Returns:
            tuple: (distances, indices) of the k nearest neighbors
        """
        if self.index is None:
            self.load_index()
            
        # search query checks
        if not isinstance(query, np.ndarray):
            query = np.array(query)
        if query.ndim == 1:
            query = query.reshape(1, -1)
            
        distances, indices = self.index.search(query.astype(np.float32), k)
        return distances, indices 