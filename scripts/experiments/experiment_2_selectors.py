import os
import gc
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score,
    roc_curve, auc, RocCurveDisplay, precision_score,
    recall_score, f1_score, classification_report
)
from spam_detector.database import DataSplitDatabaseConnection
from spam_detector.vectorizers.vectorizers import SBertEmbedder
from spam_detector.util import Log, Timer
from spam_detector.des import DESFactory
class DESExperiment:
    def __init__(self, output_dir="experiment_results"):
        self.factory = DESFactory()
        self.vectorizer = SBertEmbedder()
        self.timer = Timer()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_test_data(self):
        """Load test data from database"""
        Log().info("Loading test data...")
        db = DataSplitDatabaseConnection()
        X_test, y_test = db.get_global_test_strings_labels()
        X_test_sbert, _ = db.get_global_test_vectors_labels()
        return X_test, X_test_sbert, y_test
    
    def evaluate_des(self, des_name, des_method, X_test, X_test_sbert, y_test):
        """Evaluate a single DES method with comprehensive metrics"""
        Log().info(f"Evaluating {des_name}...")

        self.timer.start(f"{des_name} prediction")
        try:
            y_pred = des_method.predict(X_test, X_sbert=X_test_sbert)
            y_proba = des_method.predict_proba(X_test, X_sbert=X_test_sbert)
        except TypeError:
            y_pred = des_method.predict(X_test)
            y_proba = des_method.predict_proba(X_test)

        y_proba = self._ensure_proba_2d(y_proba)
        self.timer.stop()

        # Calculate metrics
        metrics = self._calculate_metrics(des_name, y_test, y_pred, y_proba)

        # generate visualizations
        self._generate_visualizations(des_name, y_test, y_pred, y_proba)

        return metrics

    
    def _calculate_metrics(self, des_name, y_true, y_pred, y_proba):
        """Calculate all evaluation metrics"""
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
        
        return {
            'algorithm': des_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'false_positive_rate': fpr,
            'false_negative_rate': fnr,
            'true_positives': tp,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'classification_report': classification_report(y_true, y_pred)
        }
    
    def _ensure_proba_2d(self, y_proba):
        """
        Make sure y_proba is 2D array with shape (n_samples, n_classes).
        If 1D (binary probabilities), convert to 2D with two columns: [P(class0), P(class1)]
        """
        y_proba = np.asarray(y_proba)
        if y_proba.ndim == 1:
            # Assume binary classification: prob of positive class given,
            # convert to two columns: prob negative = 1 - p, prob positive = p
            y_proba = np.vstack([1 - y_proba, y_proba]).T
        elif y_proba.shape[1] == 1:
            # Handle (n_samples, 1) case
            return np.hstack([1-y_proba, y_proba])
        return y_proba

    
    def _generate_visualizations(self, des_name, y_true, y_pred, y_proba):
        """Generate all visualizations for a DES method"""
        # confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])
        disp.plot(cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix - {des_name}')
        plt.savefig(os.path.join(self.output_dir, f'{des_name}_confusion_matrix.png'))
        plt.close()
        
        # ROC Curve
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {des_name}')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(self.output_dir, f'{des_name}_roc_curve.png'))
        plt.close()

        cm = confusion_matrix(y_true, y_pred, normalize='true')
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        plt.title(f'Normalized Confusion Matrix - {des_name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.savefig(os.path.join(self.output_dir, f'{des_name}_normalized_confusion_matrix.png'))
        plt.close()
        
        # save metrics to file
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        if len(y_proba.shape) == 1:
            roc_auc = roc_auc_score(y_true, y_proba)
        else:
            roc_auc = roc_auc_score(y_true, y_proba[:, 1])
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        fpr_val = fp / (fp + tn)
        fnr_val = fn / (fn + tp)
        with open(os.path.join(self.output_dir, f'{des_name}_metrics.txt'), 'w') as f:
            f.write(f"Algorithm: {des_name}\n")
            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"Precision: {precision:.4f}\n")
            f.write(f"Recall: {recall:.4f}\n")
            f.write(f"F1 Score: {f1:.4f}\n")
            f.write(f"ROC AUC: {roc_auc:.4f}\n")
            f.write(f"False Positive Rate: {fpr_val:.4f}\n")
            f.write(f"False Negative Rate: {fnr_val:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write(classification_report(y_true, y_pred))
    
    def run_experiment(self, des_method='KNORA-E', k=7, voting='weighted', anomaly_detection=False, anomaly_threshold=0.1, DFP=False):
        """Run experiment for a single DES method"""
        X_test, X_test_sbert, y_test = self.load_test_data()

        # available DES methods
        des_methods = {
            'KNORA-E': self.factory.KNORA_E,
            'KNORA-U': self.factory.KNORA_U,
            'KNORA-BI': self.factory.KNORA_BI,
            'META-DES': self.factory.META_DES
        }

        if des_method not in des_methods:
            raise ValueError(f"Invalid DES method: {des_method}. Choose from {list(des_methods.keys())}")

        # Create the selected DES model
        method = des_methods[des_method](k=k, voting=voting,
                                        anomaly_detection=anomaly_detection,
                                        anomaly_threshold=anomaly_threshold, DFP=DFP)

        # Evaluate and return result
        result = self.evaluate_des(des_method, method, X_test, X_test_sbert, y_test)
        return [result] 

    
    def _generate_comparison_visualizations(self, results):
        """Generate visualizations comparing all DES methods"""
        # Accuracy comparison bar chart
        plt.figure(figsize=(10, 6))
        algorithms = [res['algorithm'] for res in results]
        accuracies = [res['accuracy'] for res in results]
        plt.bar(algorithms, accuracies)
        plt.title('DES Algorithm Accuracy Comparison')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        plt.savefig(os.path.join(self.output_dir, 'accuracy_comparison.png'))
        plt.close()
        
        # F1 Score comparison bar chart
        plt.figure(figsize=(10, 6))
        f1_scores = [res['f1_score'] for res in results]
        plt.bar(algorithms, f1_scores)
        plt.title('DES Algorithm F1 Score Comparison')
        plt.ylabel('F1 Score')
        plt.ylim(0, 1)
        plt.savefig(os.path.join(self.output_dir, 'f1_comparison.png'))
        plt.close()
        
        # ROC AUC comparison bar chart
        plt.figure(figsize=(10, 6))
        roc_aucs = [res['roc_auc'] for res in results]
        plt.bar(algorithms, roc_aucs)
        plt.title('DES Algorithm ROC AUC Comparison')
        plt.ylabel('ROC AUC')
        plt.ylim(0, 1)
        plt.savefig(os.path.join(self.output_dir, 'roc_auc_comparison.png'))
        plt.close()
        
        # save the report
        with open(os.path.join(self.output_dir, 'full_comparison_report.txt'), 'w') as f:
            f.write("DES Algorithm Comparison Report\n")
            f.write("="*50 + "\n\n")
            for res in results:
                f.write(f"Algorithm: {res['algorithm']}\n")
                f.write(f"Accuracy: {res['accuracy']:.4f}\n")
                f.write(f"F1 Score: {res['f1_score']:.4f}\n")
                f.write(f"ROC AUC: {res['roc_auc']:.4f}\n")
                f.write(f"False Negative Rate: {res['false_negative_rate']:.4f}\n")
                f.write("-"*50 + "\n")
    
    def print_results(self, results):
        """Print formatted results"""
        print("\nDES Algorithm Comparison Results:")
        print("=" * 85)
        print(f"{'Algorithm':<15} {'Accuracy':<8} {'F1':<8} {'ROC AUC':<8} {'Precision':<8} {'Recall':<8} {'FPR':<8} {'FNR':<8}")
        print("-" * 85)
        
        for res in results:
            print(f"{res['algorithm']:<15} {res['accuracy']:.4f}    {res['f1_score']:.4f}    "
                  f"{res['roc_auc']:.4f}    {res['precision']:.4f}    {res['recall']:.4f}    "
                  f"{res['false_positive_rate']:.4f}    {res['false_negative_rate']:.4f}")
        
        print("=" * 85)
        print("Note: FPR = False Positive Rate, FNR = False Negative Rate\n")
        print(f"Results and visualizations saved to: {os.path.abspath(self.output_dir)}")


if __name__ == "__main__":
    base_results_dir = "scripts/experiments/results_pt2_exp2"
    os.makedirs(base_results_dir, exist_ok=True)
    all_results = []
    

    configs = [
        # Basic comparison
        {'des_method': 'KNORA-E', 'k': 5, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'KNORA-U', 'k': 5, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'KNORA-BI', 'k': 5, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'META-DES', 'k': 5, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        # paramater sensitivity on k values

        {'des_method': 'KNORA-E', 'k': 3, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'KNORA-U', 'k': 3, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'KNORA-BI', 'k': 3, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'META-DES', 'k': 3, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'KNORA-E', 'k': 7, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'KNORA-U', 'k': 7, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'KNORA-BI', 'k': 7, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False},
        {'des_method': 'META-DES', 'k': 7, 'voting': 'weighted', 'anomaly_detection': False, 'DFP': False}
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

        experiment = DESExperiment(output_dir=output_dir)

        results = experiment.run_experiment(
            des_method=config['des_method'],
            k=config.get('k', 7),
            voting=config.get('voting', 'weighted'),
            anomaly_detection=config.get('anomaly_detection', False),
            anomaly_threshold=config.get('threshold', 0.1),
            DFP=config.get('DFP', False),
        )

        experiment.print_results(results)
        all_results.extend(results)
    
    experiment._generate_comparison_visualizations(all_results)

    Log().info("All experiments completed")
