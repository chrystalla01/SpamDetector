import numpy as np
import faiss

from spam_detector.classifier.base import AbstractClassifier

class AnomalyDetector:
    def __init__(self, faiss_index, distance_threshold=1.0):
        """
        Anomaly email detector based on distance to nearest neighbors from dataset.
        
        Args:
            distance_threshold: Simple distance threshold - if input is farther than this from 
                              nearest neighbor, it's considered anomalous
        """
        self.distance_threshold = distance_threshold
        self.faiss_index_ = faiss_index

    def is_anomaly(self, input_embeddings):
        if self.faiss_index_ is None:
            raise ValueError("FAISS index not loaded")

        input_array = np.array(input_embeddings, dtype=np.float32)

        is_single = False
        if input_array.ndim == 1:
            input_array = input_array.reshape(1, -1)
            is_single = True
        elif input_array.ndim != 2:
            raise ValueError("Input must be a 1D or 2D array-like structure")

        distances, _ = self.faiss_index_.search(input_array, 4)
        nearest_distances = distances[:, 0]
        anomaly_flags = nearest_distances > self.distance_threshold

        return anomaly_flags[0] if is_single else anomaly_flags.tolist()
    

        
    def get_distance_to_nearest(self, input_embedding):
        """Get actual distance to nearest neighbor for finding the optimal threshold."""
        if self.faiss_index_ is None:
            raise ValueError("FAISS index not loaded")
            
        input_vector = np.array(input_embedding, dtype=np.float32).reshape(1, -1)
        distances, neighbor_indices = self.faiss_index_.search(input_vector, 1)
        return float(distances[0][0]) 