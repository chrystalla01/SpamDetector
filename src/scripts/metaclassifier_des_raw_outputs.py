import os
import sys

from src.database.metaclassifier_features_db_connection import MetaclassifierFeaturesDatabaseConnection
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

import numpy as np
from lib.deslib.des.knora_e import KNORAE
from src.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from src.classifier.implementations.LightGBM.LightGBM import LightGBM
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.util.debug import Log

X, y = EmbeddingsDatabaseConnection().get_sbert_vectors_labels_in_range(lower_bound=40000, upper_bound=50000)

LogisticRegression = LogisticRegression().load()
LightGBM = LightGBM().load()

des = KNORAE(pool_classifiers=[LightGBM, LogisticRegression]).fit(X[:1000], y[:1000])

features = des.predict_raw_meta_features(X[1001:])

MetaclassifierFeaturesDatabaseConnection().delete_feature_table()
MetaclassifierFeaturesDatabaseConnection().create_feature_table()
for feature_vector, label in zip(features, y):
    MetaclassifierFeaturesDatabaseConnection().add_feature_vector(feature_vector, label)
    

