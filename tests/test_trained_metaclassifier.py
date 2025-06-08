import os
import sys

from sklearn.metrics import accuracy_score


from spam_detector.database.metaclassifier_features_db_connection import MetaclassifierFeaturesDatabaseConnection
sys.path.append(os.path.join(os.path.dirname(__file__), '../lib'))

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
from spam_detector.classifier.implementations.OneClassSVM.OneClassSVM import OneClassSVM
from spam_detector.classifier.implementations.ExtraTrees.ExtraTrees import ExtraTrees
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from classifier.implementations.MetaClassifier.MetaClassifier import MetaClassifierLightGBM
from spam_detector.util.debug import Log

X, y = EmbeddingsDatabaseConnection().get_sbert_vectors_labels_in_range(lower_bound=1, upper_bound=70000)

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

metavoter= MetaClassifierLightGBM().load()

des = KNORAE(pool_classifiers=[LightGBMclf, LogisticRegressionclf,QDAclf, NaiveBayes, MLP, XGBoost, SVM, RandomForest, ExtraTrees], mode='selection', voting='meta', metavoter=metavoter).fit(X[:25000], y[:25000])

y_pred = des.predict(X[50001:])

Log().info(f"Ensemble accuracy with KNORA-E and a MetaVoter : {accuracy_score(y[50001:], y_pred)}")


