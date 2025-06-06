import sys
import os
import psutil
from sklearn.naive_bayes import MultinomialNB

from spam_detector.des.factory import DESFactory
from spam_detector.util.paths import PathUtil
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))
from lib.deslib.des.meta_des import METADES
from spam_detector.util.debug import Log
import cloudpickle as pickle
from spam_detector.des.email_classifier import load_training_data, load_classifiers


if __name__ == "__main__":
    X_str, X_sbert, y = DESFactory()._get_dsel_data()

    meta_clf = MultinomialNB()

    metades = METADES(pool_classifiers=DESFactory()._get_classifier_pool(), meta_classifier=meta_clf, k=5)
    metades.fit(X_str,y, X_sbert=X_sbert)

    save_path = os.path.join(PathUtil().get_pickle_file_path("metades_clf"))
    with open(save_path, "wb") as f:
        pickle.dump(meta_clf, f)
