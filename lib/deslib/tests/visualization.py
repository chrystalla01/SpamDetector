import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, RocCurveDisplay,
    accuracy_score, precision_score, recall_score, f1_score, classification_report
)

class ClassifierVisualizer:
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, labels=None, title="Confusion Matrix"):
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(cmap=plt.cm.Blues)
        plt.title(title)
        plt.show()

    @staticmethod
    def plot_roc_curve(y_true, y_score, n_classes=None, title="ROC Curve"):
        # y_score: output of predict_proba or decision_function
        if n_classes is None:
            n_classes = len(set(y_true))
        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_true, y_score[:, 1])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
        else:
            # For multiclass, plot ROC for each class
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_true == i, y_score[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, label=f'Class {i} (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend(loc="lower right")
        plt.show()

    @staticmethod
    def print_classification_metrics(y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        print(f"Accuracy : {acc:.3f}")
        print(f"Precision: {prec:.3f}")
        print(f"Recall   : {rec:.3f}")
        print(f"F1-score : {f1:.3f}")
        print("\nFull classification report:\n")
        print(classification_report(y_true, y_pred, zero_division=0))