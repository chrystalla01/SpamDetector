

import numpy as np
from spam_detector.classifier.implementations.RuleBased.RuleBased import RuleBased
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.util.debug import Log
from scipy.sparse import csr_matrix


if __name__ == "__main__":
    
    X,  y = EmbeddingsDatabaseConnection().get_all_count_vectors_labels()
    y = np.asarray(y)
    
    classifier = RuleBased()
    
    classifier.fit(X[44400:44500], y[44400: 44500])

    Log().debug(f"{classifier.predict_proba(X[5000])}") # Should be 1
    Log().debug(f"{classifier.predict_proba(X[400])}") # Should be 0