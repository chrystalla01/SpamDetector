import os
import sys

from sklearn.metrics import accuracy_score

sys.path.append(os.path.join(os.path.dirname(__file__), '../lib'))


import numpy as np
from lib.deslib.des.knora_e import KNORAE
from src.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from src.classifier.implementations.LightGBM.LightGBM import LightGBM
from src.classifier.implementations.QDA.QDA import QDA
from src.classifier.implementations.NaiveBayes.NaiveBayes import NaiveBayes
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.database.data_split_database_connection import DataSplitDatabaseConnection
from src.classifier.implementations.MLP.MLP import MLP
from src.classifier.implementations.XGBoost.XGBoost import XGBoost
from src.classifier.implementations.SVM.SVM import SVM
from src.classifier.implementations.RandomForest.RandomForest import RandomForest
from src.classifier.implementations.ExtraTrees.ExtraTrees import ExtraTrees
from src.classifier.implementations.LinkSourceAnalyzer.LinkSourceAnalyzer import RuleBasedLinkClassifier
from src.classifier.implementations.LSTM.LSTM import LSTMClassifier
from sklearn.utils import shuffle

from src.util.debug import Log

X_dsel, y_dsel = DataSplitDatabaseConnection().get_dsel_strings_labels()
X_dsel_vec, y_dsel_vec = DataSplitDatabaseConnection().get_classifier_pool_vectors_labels()
X_test, y_test = DataSplitDatabaseConnection().get_global_test_strings_labels()
X_test_vec, y_test_vec = DataSplitDatabaseConnection().get_global_test_vectors_labels()


X_dsel, y_dsel = shuffle(X_dsel, y_dsel, random_state=99) #just shuffling for proper learning
X_dsel_vec, y_dsel_vec = shuffle(X_dsel_vec, y_dsel_vec, random_state=99) #just shuffling for proper learning
X_test, y_test = shuffle(X_test, y_test, random_state=99)
X_test_vec, y_test_vec = shuffle(X_test_vec, y_test_vec, random_state=99)



LogisticRegression = LogisticRegression().load()
LightGBM = LightGBM().load()
QDAclf = QDA().load()
NaiveBayes = NaiveBayes().load()
MLP = MLP().load()
XGBoost = XGBoost().load()
SVM = SVM().load()
RandomForest =  RandomForest().load()
ExtraTrees= ExtraTrees().load()
RuleBasedLinkClassifier = RuleBasedLinkClassifier().load()
LSTM = LSTMClassifier().load()
# RuleBased = RuleBased().load()


#Log().info(f"DSEL true labels : {y_dsel[:1000]}")

des = KNORAE(pool_classifiers=[LightGBM, LogisticRegression,QDAclf, NaiveBayes, MLP, RandomForest, ExtraTrees, SVM, XGBoost, RuleBasedLinkClassifier, LSTM], mode='selection', voting='soft', DFP=False).fit(X_dsel[:1000], y_dsel[:1000], X_sbert=X_dsel_vec[:1000])

y_pred = des.predict(X_test[:1000])

Log().info(f"Accuracy score : {accuracy_score(y_pred=y_pred, y_true=y_test[:1000])}")
