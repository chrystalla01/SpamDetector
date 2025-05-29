
from typing import Any, List

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from src.classifier.implementations.MetaClassifier.MetaClassifier import MetaClassifier
from src.database.metaclassifier_features_db_connection import MetaclassifierFeaturesDatabaseConnection
from src.util.debug import Log


def _train_test_split(X : List[Any] | np.ndarray, y : List[Any] | np.ndarray) -> tuple[Any, Any, Any, Any]:
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=99, shuffle=True, train_size=0.8
    )
    return X_train, X_test, y_train, y_test


_metavoter_db = MetaclassifierFeaturesDatabaseConnection()
Log().info("Loading data...")

X_all, y_all = _metavoter_db.get_all_feature_vectors_labels()
X_train, X_test, y_train, y_test = _train_test_split(X_all, y_all)

X_all = np.asarray(X_all)
X_train = np.asarray(X_train)
X_test = np.asarray(X_test)

y_all = np.asarray(y_all)
y_train = np.asarray(y_train)
y_test = np.asarray(y_test)

classifier = MetaClassifier().load()

f1 = f1_score(y_pred=classifier.predict(X_test), y_true=y_test)
roc_auc = roc_auc_score(y_score=classifier.predict(X_test), y_true=y_test)

Log().info(f"F1 score : {f1}, ROC AUC : {roc_auc}")
