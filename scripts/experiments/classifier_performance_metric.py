
import gc

from spam_detector.classifier.implementations import LogisticRegression
from spam_detector.classifier.implementations import LightGBM
from spam_detector.classifier.implementations import QDA
from spam_detector.classifier.implementations import MLP
from spam_detector.classifier.implementations import XGBoost
from spam_detector.classifier.implementations import SVM
from spam_detector.classifier.implementations import RandomForest
from spam_detector.classifier.implementations import ExtraTrees
from spam_detector.classifier.implementations import RuleBasedLinkClassifier
from spam_detector.classifier.implementations import RuleBased
from spam_detector.classifier.implementations import LSTM
from spam_detector.classifier.implementations import NaiveBayes
from spam_detector.classifier.implementations import BERT

from spam_detector.database import DataSplitDatabaseConnection

from spam_detector.util import Log
from spam_detector.util.performance import plot_confusion_matrix, print_classification_metrics, plot_roc_curve
from spam_detector.des import DESFactory


def run_suite(y_pred, y_pred_proba, y_test, clf_name):
    Log().info(f"Performance suite for {clf_name} :")
    print_classification_metrics(y_pred=y_pred, y_true=y_test)
    plot_roc_curve(y_true=y_test, y_score=y_pred_proba, n_classes=2, title=f"{clf_name} ROC Curve")
    plot_confusion_matrix(y_true=y_test, y_pred=y_pred, labels=['Ham', 'Spam'])
    
    
X_test_str, placeholder = DataSplitDatabaseConnection().get_global_test_strings_labels()
X_test_sbert, y_test = DataSplitDatabaseConnection().get_global_test_vectors_labels()
X_test_count, placeholder = DataSplitDatabaseConnection().get_global_test_count_vectors_labels()
del placeholder
gc.collect()

classifiers = DESFactory()._get_classifier_pool()

if classifiers is not None:
    for classifier in classifiers:
        data_tag = classifier.get_data_type()
        if data_tag == 'RawText':
            y_pred, y_pred_proba = classifier.predict(X_test_str), classifier.predict_proba(X_test_str)
        elif data_tag == 'SBERTVector':
            y_pred, y_pred_proba = classifier.predict(X_test_sbert), classifier.predict_proba(X_test_sbert)
        else:
            y_pred, y_pred_proba = classifier.predict(X_test_count), classifier.predict_proba(X_test_count)
        
        run_suite(y_pred=y_pred, y_pred_proba=y_pred_proba, y_test=y_test, clf_name=classifier.__class__.__name__)

classifier = BERT().load()
y_pred, y_pred_proba = classifier.predict(X_test_str), classifier.predict_proba(X_test_str)
run_suite(y_pred=y_pred, y_pred_proba=y_pred_proba, y_test=y_test, clf_name=classifier.__class__.__name__)
