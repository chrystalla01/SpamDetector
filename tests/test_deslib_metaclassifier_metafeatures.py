import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '../lib'))


import numpy as np
from lib.deslib.des.knora_e import KNORAE
from spam_detector.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from spam_detector.classifier.implementations.LightGBM.LightGBM import LightGBM
from spam_detector.classifier.implementations.QDA.QDA import QDA
from spam_detector.classifier.implementations.NaiveBayes.NaiveBayes import NaiveBayes
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.classifier.implementations.MLP.MLP import MLP
from spam_detector.classifier.implementations.XGBoost.XGBoost import XGBoost
from spam_detector.classifier.implementations.SVM.SVM import SVM
from spam_detector.classifier.implementations.RandomForest.RandomForest import RandomForest
from spam_detector.classifier.implementations.OneClassSVM.OneClassSVM import OneClassSVM
from spam_detector.classifier.implementations.ExtraTrees.ExtraTrees import ExtraTrees
from classifier.implementations.MetaClassifier.MetaClassifier import MetaClassifierLightGBM
from spam_detector.util.debug import Log

X, y = EmbeddingsDatabaseConnection().get_sbert_vectors_labels_in_range(lower_bound=44400, upper_bound=44500)

LogisticRegression = LogisticRegression().load()
LightGBM = LightGBM().load()
QDAclf = QDA().load()
NaiveBayes = NaiveBayes().load()
MLP = MLP().load()
XGBoost = XGBoost().load()
SVM = SVM().load()
RandomForest =  RandomForest().load()
OneClassSVM = OneClassSVM().load()
ExtraTrees= ExtraTrees().load()

Metaclassifier = MetaClassifierLightGBM().load()


des = KNORAE(pool_classifiers=[LightGBM, LogisticRegression,QDAclf, NaiveBayes, MLP, RandomForest, ExtraTrees, SVM, XGBoost], mode='selection', voting='soft', DFP=False).fit(X, y)

Log().debug(f"Metafeatures : [entropy] [///disagreement] [min_distance] [max_distance] [avg_distance] [[competency, ham_proba, spam_proba]*n_classifiers] [dfp_mask]")
Log().debug(f"Metafeatures : {des.predict_raw_meta_features(X[1].reshape(1, -1))}") # Should be spam
Log().debug(f"Metafeatures : {des.predict_raw_meta_features(X[4].reshape(1, -1))}")
Log().debug(f"Metafeatures : {des.predict_raw_meta_features(X[89].reshape(1, -1))}")