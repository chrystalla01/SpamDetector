


import numpy as np
from lib.deslib.des.knora_e import KNORAE
from src.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from src.classifier.implementations.LightGBM.LightGBM import LightGBM
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.util.debug import Log


if __name__ == "__main__":
    X, y = EmbeddingsDatabaseConnection().get_sbert_vectors_labels_in_range(lower_bound=44400, upper_bound=44500)
    
    LogisticRegression = LogisticRegression().load()
    LightGBM = LightGBM().load()
    
    des = KNORAE(pool_classifiers=[LightGBM, LogisticRegression]).fit(X, y)
    Log().debug(f"{des.predict(X[1].reshape(1, -1))}") # Should be 1
    Log().debug(f"{des.predict(X[100].reshape(1, -1))}") # Should be 0
    