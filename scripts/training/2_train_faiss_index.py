import os
import faiss
import numpy as np
from spam_detector.util.paths import PathUtil
from spam_detector.database.data_split_database_connection import DataSplitDatabaseConnection

index_file_path = os.path.join(PathUtil().get_data_path(), "faiss", "dsel.index")

X, y = DataSplitDatabaseConnection().get_dsel_vectors_labels()

X = np.atleast_2d(X).astype(np.float32)
X = np.ascontiguousarray(X)
d = X.shape[1]

index = faiss.IndexFlatL2(d)
index.add(x=X)

os.makedirs(os.path.dirname(index_file_path), exist_ok=True)
faiss.write_index(index, index_file_path)

def _prepare_knn_algorithm(self, X, d):
    if self.algorithm == 'brute':
        self.index_ = self.faiss.IndexFlatL2(d)
    elif self.algorithm == 'voronoi':
        quantizer = self.faiss.IndexFlatL2(d)
        self.index_ = self.faiss.IndexIVFFlat(quantizer, d, self.n_cells)
        self.index_.train(X)
        self.index_.nprobe = self.n_probes
    elif self.algorithm == 'hierarchical':
        self.index_ = self.faiss.IndexHNSWFlat(d, 32)
        self.index_.hnsw.efConstruction = 40
    else:
        raise ValueError("Invalid algorithm option."
                         " Expected ['brute', 'voronoi', 'hierarchical'], "
                         "got {}" .format(self.algorithm))

