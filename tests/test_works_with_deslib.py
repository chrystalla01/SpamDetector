

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../lib'))


import numpy as np
from lib.deslib.des.knora_e import KNORAE
from spam_detector.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from spam_detector.classifier.implementations.LightGBM.LightGBM import LightGBM
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.util.debug import Log

X, y = EmbeddingsDatabaseConnection().get_sbert_vectors_labels_in_range(lower_bound=44400, upper_bound=44500)

LogisticRegression = LogisticRegression().load()
LightGBM = LightGBM().load()

des = KNORAE(pool_classifiers=[LightGBM, LogisticRegression]).fit(X, y)
Log().debug(f"Predicted : {des.predict(X[1].reshape(1, -1))}; Actual : 1") # Should be 1
Log().debug(f"Predicted : {des.predict(X[100].reshape(1, -1))}; Actual : 0") # Should be 0