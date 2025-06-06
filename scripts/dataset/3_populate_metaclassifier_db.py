import os
import sys

from spam_detector.des.factory import DESFactory
from spam_detector.database.metaclassifier_features_db_connection import MetaclassifierFeaturesDatabaseConnection
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

import numpy as np
from lib.deslib.des.knora_e import KNORAE
from spam_detector.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from spam_detector.classifier.implementations.LightGBM.LightGBM import LightGBM
from spam_detector.classifier.implementations.QDA.QDA import QDA
from spam_detector.classifier.implementations.NaiveBayes.NaiveBayes import NaiveBayes
from spam_detector.classifier.implementations.MLP.MLP import MLP
from spam_detector.classifier.implementations.XGBoost.XGBoost import XGBoost
from spam_detector.classifier.implementations.SVM.SVM import SVM
from spam_detector.classifier.implementations.RandomForest.RandomForest import RandomForest
from spam_detector.classifier.implementations.ExtraTrees.ExtraTrees import ExtraTrees
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.util.debug import Log

X, X_sbert, y = DESFactory().KNORA_E()

des = KNORAE(pool_classifiers=[LightGBMclf, LogisticRegressionclf,QDAclf, NaiveBayes, MLP, XGBoost, SVM, RandomForest, ExtraTrees], mode='selection', voting='soft').fit(X[:25000], y[:25000])

features = des.predict_raw_meta_features(X[25001:])
#pred_act = des.predict(X[25001:])

MetaclassifierFeaturesDatabaseConnection().delete_feature_table()
MetaclassifierFeaturesDatabaseConnection().create_feature_table()
for feature_vector, label in zip(features, y[25001:]):
    MetaclassifierFeaturesDatabaseConnection().add_feature_vector(feature_vector, label)
    

