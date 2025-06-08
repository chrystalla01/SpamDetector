import os
from sklearn.naive_bayes import MultinomialNB

from spam_detector.des import DESFactory
from spam_detector.util import PathUtil
from deslib.des import METADES
from spam_detector.util import Log
import cloudpickle as pickle


if __name__ == "__main__":
    X_str, X_sbert, y = DESFactory()._get_dsel_data()

    meta_clf = MultinomialNB()

    metades = METADES(pool_classifiers=DESFactory()._get_classifier_pool(), meta_classifier=meta_clf, k=5)
    metades.fit(X_str,y, X_sbert=X_sbert)

    save_path = os.path.join(PathUtil().get_pickle_file_path("metades_clf"))
    with open(save_path, "wb") as f:
        pickle.dump(meta_clf, f)
