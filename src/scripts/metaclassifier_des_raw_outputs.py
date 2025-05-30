import os
import sys

from src.database.metaclassifier_features_db_connection import MetaclassifierFeaturesDatabaseConnection
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

import numpy as np
from lib.deslib.des.knora_e import KNORAE
from src.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from src.classifier.implementations.LightGBM.LightGBM import LightGBM
from src.classifier.implementations.QDA.QDA import QDA
from src.classifier.implementations.NaiveBayes.NaiveBayes import NaiveBayes
from src.classifier.implementations.MLP.MLP import MLP
from src.classifier.implementations.XGBoost.XGBoost import XGBoost
from src.classifier.implementations.SVM.SVM import SVM
from src.classifier.implementations.RandomForest.RandomForest import RandomForest
from src.classifier.implementations.OneClassSVM.OneClassSVM import OneClassSVM
from src.classifier.implementations.ExtraTrees.ExtraTrees import ExtraTrees
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.util.debug import Log

X, y = EmbeddingsDatabaseConnection().get_sbert_vectors_labels_in_range(lower_bound=1, upper_bound=50000)

LogisticRegressionclf = LogisticRegression().load()
LightGBMclf = LightGBM().load()
QDAclf = QDA().load()
NaiveBayes = NaiveBayes().load()
MLP = MLP().load()
XGBoost = XGBoost().load()
SVM = SVM().load()
RandomForest =  RandomForest().load()
OneClassSVM = OneClassSVM().load()
ExtraTrees= ExtraTrees().load()

des = KNORAE(pool_classifiers=[LightGBMclf, LogisticRegressionclf,QDAclf, NaiveBayes, MLP, XGBoost, SVM, RandomForest, ExtraTrees], mode='selection', voting='soft').fit(X[:25000], y[:25000])

features = des.predict_raw_meta_features(X[25001:])
#pred_act = des.predict(X[25001:])

MetaclassifierFeaturesDatabaseConnection().delete_feature_table()
MetaclassifierFeaturesDatabaseConnection().create_feature_table()
for feature_vector, label in zip(features, y[25001:]):
    MetaclassifierFeaturesDatabaseConnection().add_feature_vector(feature_vector, label)
    

