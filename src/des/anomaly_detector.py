import numpy as np
import faiss

class AnomalyDetector:
    def __init__(self, distance_threshold=1.0):
        """
        Anomaly email detector based on distance to nearest neighbors from dataset.
        
        Args:
            distance_threshold: Simple distance threshold - if input is farther than this from 
                              nearest neighbor, it's considered anomalous
        """
        self.distance_threshold = distance_threshold
        self.faiss_index_ = None
        
    def load_index(self, index_path):
        """Load existing FAISS index."""
        self.faiss_index_ = faiss.read_index(index_path)
        
    def is_anomaly(self, input_embedding):
        """
        Check if input is anomalous based just on distance threshold.
        
        Args:
            input_embedding: The embedding vector of the input
            
        Returns:
            bool: True if anomalous else False
        """
        if self.faiss_index_ is None:
            raise ValueError("FAISS index not loaded")
            
        # Convert to right format (for FAISS)
        input_vector = np.array(input_embedding, dtype=np.float32).reshape(1, -1)
        
        # Find nearest neighbor distance using FAISS (note: the neighbor indices are not used)
        distances, neighbor_indices = self.faiss_index_.search(input_vector, 1)
        nearest_distance = distances[0][0]
        
        return nearest_distance > self.distance_threshold
        
    def get_distance_to_nearest(self, input_embedding):
        """Get actual distance to nearest neighbor for finding the optimal threshold."""
        if self.faiss_index_ is None:
            raise ValueError("FAISS index not loaded")
            
        input_vector = np.array(input_embedding, dtype=np.float32).reshape(1, -1)
        distances, neighbor_indices = self.faiss_index_.search(input_vector, 1)
        return float(distances[0][0]) 