import sys
import os
import psutil
from sklearn.naive_bayes import MultinomialNB
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))
from lib.deslib.des.meta_des import METADES
from src.util.debug import Log
import cloudpickle as pickle
from src.des.email_classifier import load_training_data, load_classifiers


if __name__ == "__main__":
    X_train, y_train = load_training_data()

    try:
        base_classifiers = list(load_classifiers().values())
        print(f"[DEBUG] Loaded {len(base_classifiers)} classifiers")
        for i, clf in enumerate(base_classifiers):
            print(f"[DEBUG] Checking if classifier {i} is fitted: {type(clf)}")
            if not clf.__sklearn_is_fitted__():
                print(f"[DEBUG] Fitting classifier {i}")
                clf.fit(X_train, y_train)
        print("[DEBUG] Finished fitting classifiers")
    except Exception as e:
        print(f"[ERROR] Exception while loading or fitting classifiers: {e}")
        raise

    meta_clf = MultinomialNB()

    metades = METADES(pool_classifiers=base_classifiers, meta_classifier=meta_clf, k=5)

    print(f"[DEBUG] Memory usage before METADES training: {psutil.virtual_memory().used / 1e9:.2f} GB")


    metades.fit(X_train, y_train)

    print(f"[DEBUG] Memory usage after METADES training: {psutil.virtual_memory().used / 1e9:.2f} GB")

    save_path = os.path.join(os.path.dirname(__file__), "trained_meta_clf.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(meta_clf, f)

    print(f"[INFO] Trained meta-classifier saved as '{save_path}'")
