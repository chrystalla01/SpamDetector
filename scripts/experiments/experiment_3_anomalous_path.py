import os
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
import psutil
import time
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score,
    roc_curve, auc, precision_score, recall_score, f1_score, classification_report
)
from spam_detector.database import DataSplitDatabaseConnection
from spam_detector.vectorizers.vectorizers import SBertEmbedder
from spam_detector.util import Log, Timer
from spam_detector.des import DESFactory

class DESExperimentRQ3:
    def __init__(self, output_dir="experiment_results_rq3"):
        self.factory = DESFactory()
        self.vectorizer = SBertEmbedder()
        self.timer = Timer()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def load_test_data_with_anomalies(self, anomaly_threshold=0.1, anomaly_fraction=None):
        """
        Load test data and flag which samples are anomalous using the factory.py's anomaly detector.
        """
        Log().info("Loading test data and detecting anomalies using factory.py anomaly detector...")
        db = DataSplitDatabaseConnection()
        X_test, y_test = db.get_global_test_strings_labels()
        X_test_sbert, _ = db.get_global_test_vectors_labels()

        # Get the anomaly detector from the factory and set the threshold
        anomaly_detector = self.factory._get_anomaly_detector()
        anomaly_detector.distance_threshold = anomaly_threshold

        # Use the anomaly detector to flag anomalies in the test set
        is_anomaly_flags = [anomaly_detector.is_anomaly(x_sbert) for x_sbert in X_test_sbert]
        anomaly_indices = [i for i, flag in enumerate(is_anomaly_flags) if flag]

        return X_test, X_test_sbert, y_test, anomaly_indices

    def evaluate_des(self, des_name, des_method, X_test, X_test_sbert, y_test, anomaly_indices):
        """Evaluate a DES method and report metrics, including on anomalies and computational overhead."""
        Log().info(f"Evaluating {des_name}...")

        # Start measuring time and memory
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024 * 1024)  # in MB
        cpu_times_before = process.cpu_times()
        wall_time_start = time.perf_counter()

        self.timer.start(f"{des_name} prediction")
        try:
            y_pred = des_method.predict(X_test, X_sbert=X_test_sbert)
            y_proba = des_method.predict_proba(X_test, X_sbert=X_test_sbert)
        except TypeError:
            y_pred = des_method.predict(X_test)
            y_proba = des_method.predict_proba(X_test)
        self.timer.stop()

        wall_time_end = time.perf_counter()
        mem_after = process.memory_info().rss / (1024 * 1024)  # in MB
        cpu_times_after = process.cpu_times()

        elapsed_time = wall_time_end - wall_time_start
        cpu_time = (cpu_times_after.user + cpu_times_after.system) - (cpu_times_before.user + cpu_times_before.system)
        mem_used = mem_after - mem_before

        # Calculate metrics
        metrics = self._calculate_metrics(
            des_name, y_test, y_pred, y_proba, anomaly_indices,
            elapsed_time=elapsed_time,
            cpu_time=cpu_time,
            mem_used=mem_used
        )

        return metrics

    def _calculate_metrics(self, des_name, y_true, y_pred, y_proba, anomaly_indices, elapsed_time=0, cpu_time=0, mem_used=0):
        """Calculate all evaluation metrics, including for anomalies and computational overhead."""
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        Log().debug(f"{des_name} y_proba shape: {y_proba.shape}")
        if len(y_proba.shape) == 1:
            roc_auc = roc_auc_score(y_true, y_proba)
        else:
            roc_auc = roc_auc_score(y_true, y_proba[:, 1])

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        fpr = fp / (fp + tn)
        fnr = fn / (fn + tp)

        # Metrics for anomalous samples only
        anomaly_mask = np.zeros(len(y_true), dtype=bool)
        for idx in anomaly_indices:
            anomaly_mask[idx] = True

        y_true_anom = np.array(y_true)[anomaly_mask]
        y_pred_anom = np.array(y_pred)[anomaly_mask]
        if len(y_true_anom) > 0:
            fn_anom = np.sum((y_true_anom == 1) & (y_pred_anom == 0))
            tp_anom = np.sum((y_true_anom == 1) & (y_pred_anom == 1))
            fnr_anom = fn_anom / (fn_anom + tp_anom) if (fn_anom + tp_anom) > 0 else 0.0
        else:
            fnr_anom = None

        return {
            'algorithm': des_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'false_positive_rate': fpr,
            'false_negative_rate': fnr,
            'anomaly_false_negative_rate': fnr_anom,
            'classification_report': classification_report(y_true, y_pred),
            'elapsed_time_sec': elapsed_time,
            'cpu_time_sec': cpu_time,
            'mem_used_mb': mem_used
        }

    def _ensure_proba_2d(self, y_proba):
        y_proba = np.asarray(y_proba)
        if y_proba.ndim == 1:
            y_proba = np.vstack([1 - y_proba, y_proba]).T
        elif y_proba.shape[1] == 1:
            return np.hstack([1-y_proba, y_proba])
        return y_proba

    def run_experiment(self, des_method='KNORA-E', k=7, voting='weighted', anomaly_detection=False, anomaly_threshold=0.1, DFP=False, anomaly_fraction=0.05):
        """Run experiment for a single DES method with anomalous data."""
        X_test, X_test_sbert, y_test, anomaly_indices = self.load_test_data_with_anomalies(anomaly_fraction=anomaly_fraction)

        # --- LIMIT THE NUMBER OF FEATURES FOR ALL CLASSIFIERS ---
        max_features = 50  # Try 50, as 100 may still be too high for numexpr
        if hasattr(X_test, 'iloc'):
            X_test = X_test.iloc[:, :max_features]
        elif hasattr(X_test, 'shape') and len(X_test.shape) == 2:
            X_test = X_test[:, :max_features]
        # --------------------------------------------------------

        des_methods = {
            'KNORA-E': self.factory.KNORA_E,
            'KNORA-U': self.factory.KNORA_U,
            'KNORA-BI': self.factory.KNORA_BI,
            'META-DES': self.factory.META_DES
        }

        if des_method not in des_methods:
            raise ValueError(f"Invalid DES method: {des_method}. Choose from {list(des_methods.keys())}")

        method = des_methods[des_method](k=k, voting=voting,
                                         anomaly_detection=anomaly_detection,
                                         anomaly_threshold=anomaly_threshold, DFP=DFP)

        result = self.evaluate_des(des_method, method, X_test, X_test_sbert, y_test, anomaly_indices)
        return [result]

    def print_results(self, results):
        print("\nDES Algorithm Comparison Results (RQ3):")
        print("=" * 120)
        print(f"{'Algorithm':<15} {'Accuracy':<8} {'F1':<8} {'ROC AUC':<8} {'Precision':<8} {'Recall':<8} {'FPR':<8} {'FNR':<8} {'Anom FNR':<10} {'Time(s)':<8} {'CPU(s)':<8} {'Mem(MB)':<8}")
        print("-" * 120)
        for res in results:
            print(f"{res['algorithm']:<15} {res['accuracy']:.4f}    {res['f1_score']:.4f}    "
                  f"{res['roc_auc']:.4f}    {res['precision']:.4f}    {res['recall']:.4f}    "
                  f"{res['false_positive_rate']:.4f}    {res['false_negative_rate']:.4f}    "
                  f"{res['anomaly_false_negative_rate'] if res['anomaly_false_negative_rate'] is not None else 'NA':<10} "
                  f"{res['elapsed_time_sec']:.2f}    {res['cpu_time_sec']:.2f}    {res['mem_used_mb']:.2f}")
        print("=" * 120)
        print("Note: FPR = False Positive Rate, FNR = False Negative Rate, Anom FNR = False Negative Rate on detected anomalies\n")
        print(f"Results and visualizations saved to: {os.path.abspath(self.output_dir)}")

        # --- Save results to metrics.txt---
        results_file = os.path.join(self.output_dir, "metrics.txt")
        with open(results_file, "w") as f:
            for res in results:
                f.write(f"{res['algorithm']:<15} {res['accuracy']:.4f}    {res['f1_score']:.4f}    "
                        f"{res['roc_auc']:.4f}    {res['precision']:.4f}    {res['recall']:.4f}    "
                        f"{res['false_positive_rate']:.4f}    {res['false_negative_rate']:.4f}    "
                        f"{res['anomaly_false_negative_rate'] if res['anomaly_false_negative_rate'] is not None else 'NA':<10} "
                        f"{res['elapsed_time_sec']:.2f}    {res['cpu_time_sec']:.2f}    {res['mem_used_mb']:.2f}\n")

if __name__ == "__main__":
    base_results_dir = "experiments/results_exp3"

    configs = [
        # With ALBERT escalation (anomaly_detection=True)
        {'des_method': 'META-DES', 'k': 5, 'voting': 'weighted', 'anomaly_detection': True, 'DFP': True, 'threshold': 0.15, 'anomaly_fraction': 0.05},
        # Without ALBERT escalation (anomaly_detection=False)
        {'des_method': 'META-DES', 'k': 5, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': True, 'threshold': 0.15, 'anomaly_fraction': 0.05},
    ]

    for i, config in enumerate(configs, start=1):
        print(f"\nRunning experiment configuration {i}/{len(configs)}: {config}")

        folder_name = (
            f"k{config.get('k', 7)}"
            f"_v{config.get('voting', 'weighted')}"
            f"_a{int(config.get('anomaly_detection', False))}"
            f"_t{config.get('threshold', 'NA')}"
            f"_dfp{int(config.get('DFP', False))}"
        )

        output_dir = os.path.join(base_results_dir, folder_name)
        os.makedirs(output_dir, exist_ok=True)

        experiment = DESExperimentRQ3(output_dir=output_dir)

        results = experiment.run_experiment(
            des_method=config['des_method'],
            k=config.get('k', 7),
            voting=config.get('voting', 'weighted'),
            anomaly_detection=config.get('anomaly_detection', False),
            anomaly_threshold=config.get('threshold', 0.1),
            DFP=config.get('DFP', False),
            anomaly_fraction=config.get('anomaly_fraction', 0.05),
        )

        experiment.print_results(results)

    Log().info("All RQ3 experiments completed successfully!")