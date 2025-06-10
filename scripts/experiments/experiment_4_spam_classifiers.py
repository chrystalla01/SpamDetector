import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from src.des.factory import DESFactory
from src.util.debug import Log
from src.database.data_split_database_connection import DataSplitDatabaseConnection
from src.classifier.classifier_manager import ClassifierManager
from sklearn.metrics import confusion_matrix
from src.vectorizer.vectorizers import SBertEmbedder
import time


def calculate_fpr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fp / (fp + tn) if (fp + tn) > 0 else 0.0

def calculate_fnr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fn / (fn + tp) if (fn + tp) > 0 else 0.0


def load_link_test_set():
    X, y = DataSplitDatabaseConnection().get_global_test_strings_labels()
    Log().info(f"Loaded {len(X)} test samples")
    return X, y


def load_dsel_data():
    return DataSplitDatabaseConnection().get_dsel_strings_labels()


def main():
    start_time = time.time()
    X_test, y_test = load_link_test_set()
    Log().info("Computing SBERT embeddings for test set...")
    X_sbert_test = SBertEmbedder().vectorize(X_test)
    Log().info(f"SBERT embeddings shape: {X_sbert_test.shape}")
    X_dsel, y_dsel = load_dsel_data()
    all_classifiers_dict = ClassifierManager().get_all_classifiers()
    Log().info(f"Available classifiers: {list(all_classifiers_dict.keys())}")
    spam_classifier_names = [
        'LinkSourceAnalyzer',
        'LSTM'
    ]
    unstable = [
        'MetaClassifier',
        'RuleBased'
    ]
    full_pool = []
    reduced_pool = []
    for name, clf in all_classifiers_dict.items():
        if name in unstable:
            Log().info(f"Skipping unstable classifier: {name}")
            continue
        full_pool.append(clf)
        if name not in spam_classifier_names:
            reduced_pool.append(clf)
    Log().info(f"Full pool size: {len(full_pool)}")
    Log().info(f"Reduced pool size: {len(reduced_pool)}")

    def run_experiment(classifier_pool, des_type):
        Log().info(f"Running {des_type} with {len(classifier_pool)} classifiers...")
        factory = DESFactory()
        factory._classifier_pool = classifier_pool
        if des_type == 'knorae':
            des = factory.KNORA_E()
        else:
            raise ValueError(f"Unsupported DES type: {des_type}")
        y_pred = des.predict(X_test, X_sbert=X_sbert_test)
        fpr = calculate_fpr(y_test, y_pred)
        fnr = calculate_fnr(y_test, y_pred)
        return fpr, fnr

    results = {}
    for des_type in ['knorae']:
        fpr_all, fnr_all = run_experiment(full_pool, des_type)
        fpr_no_spam, fnr_no_spam = run_experiment(reduced_pool, des_type)
        results[des_type] = {
            'all': {'fpr': fpr_all, 'fnr': fnr_all},
            'no_spam': {'fpr': fpr_no_spam, 'fnr': fnr_no_spam}
        }

    end_time = time.time()
    duration = end_time - start_time

    print("\n===== Experiment 4 Results: FPR and FNR with and without Spam Classifiers =====")
    print(f"Test set: {len(X_test)} malicious link emails")
    print(f"Experiment duration: {duration/60:.1f} minutes")
    unique, counts = np.unique(y_test, return_counts=True)
    print("\nClass Distribution:")
    for label, count in zip(unique, counts):
        print(f"Class {label}: {count} samples ({count/len(y_test)*100:.1f}%)")
    for des_type, res in results.items():
        fpr_diff = res['no_spam']['fpr'] - res['all']['fpr']
        fnr_diff = res['no_spam']['fnr'] - res['all']['fnr']
        fpr_interpretation = (
            "Spam classifiers IMPROVED detection (lower FPR)" if fpr_diff > 0
            else "Spam classifiers HARMED detection (higher FPR)" if fpr_diff < 0
            else "Spam classifiers had NO IMPACT on FPR"
        )
        fnr_interpretation = (
            "Spam classifiers IMPROVED detection (lower FNR)" if fnr_diff > 0
            else "Spam classifiers HARMED detection (higher FNR)" if fnr_diff < 0
            else "Spam classifiers had NO IMPACT on FNR"
        )
        print(f"\n{des_type.upper()} Results:")
        print(f"FPR (all) = {res['all']['fpr']:.4f}, FPR (no spam) = {res['no_spam']['fpr']:.4f}")
        print(f"FPR Difference: {fpr_diff:+.4f} - {fpr_interpretation}")
        print(f"FNR (all) = {res['all']['fnr']:.4f}, FNR (no spam) = {res['no_spam']['fnr']:.4f}")
        print(f"FNR Difference: {fnr_diff:+.4f} - {fnr_interpretation}")

if __name__ == "__main__":
    main()
