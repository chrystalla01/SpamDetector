import gc
import os
import sys

import numpy as np

from deslib.des import KNORAU
from deslib.des import KNORAE
from deslib.des import KNORABI
from deslib.des import METADES
from spam_detector.database import DataSplitDatabaseConnection
from spam_detector.des import DESFactory
from spam_detector.database import MetaclassifierFeaturesDatabaseConnection

from spam_detector.util import Log

X_dsel, X_dsel_sbert, y_dsel = DESFactory()._get_dsel_data()
X_meta, placeholder = DataSplitDatabaseConnection().get_meta_classifier_strings_labels()
X_meta_sbert, y_meta = DataSplitDatabaseConnection().get_meta_classifier_vectors_labels()

del placeholder
gc.collect()

des = KNORAE(pool_classifiers=DESFactory()._get_classifier_pool(), mode='selection', voting='soft').fit(X_dsel, y_dsel, X_sbert=X_dsel_sbert)
#des = KNORAU(pool_classifiers=DESFactory()._get_classifier_pool(),  mode='selection', voting='soft').fit(X_dsel, y_dsel, X_sbert=X_dsel_sbert)
#des = KNORABI(pool_classifiers=DESFactory()._get_classifier_pool(),  mode='selection', voting='soft').fit(X_dsel, y_dsel, X_sbert=X_dsel_sbert)
#des = METADES(pool_classifiers=DESFactory()._get_classifier_pool(),  mode='selection', voting='soft').fit(X_dsel, y_dsel, X_sbert=X_dsel_sbert)


features = des.predict_raw_meta_features(X_meta, X_sbert=X_meta_sbert)

Log().info("Finished gathering meta feature vectors")

MetaclassifierFeaturesDatabaseConnection().delete_feature_table()
MetaclassifierFeaturesDatabaseConnection().create_feature_table()

MetaclassifierFeaturesDatabaseConnection().add_feature_vectors(feature_array=features, label_array=y_meta)
    

