import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from lib.deslib.des.knora_bi import KNORABI

class ClassifierVisualizer:
    @staticmethod
    def print_classification_metrics(y_true, y_pred):
        from sklearn.metrics import classification_report
        print(classification_report(y_true, y_pred))

    @staticmethod
    def plot_confusion_matrix(y_true, y_pred):
        from sklearn.metrics import ConfusionMatrixDisplay
        disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
        disp.plot()
        plt.show()

    @staticmethod
    def plot_roc_curve(y_true, y_proba):
        from sklearn.metrics import RocCurveDisplay
        disp = RocCurveDisplay.from_predictions(y_true, y_proba[:, 1])
        disp.plot()
        plt.show()

if __name__ == "__main__":
    # Setup data and classifier
    X, y = make_classification(n_samples=200, n_features=5, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    pool = [DecisionTreeClassifier(max_depth=3, random_state=i).fit(X_train, y_train) for i in range(3)]
    knorabi = KNORABI(pool_classifiers=pool, k=7)
    knorabi.fit(X_train, y_train)
    y_pred = knorabi.predict(X_test)
    y_proba = knorabi.predict_proba(X_test)

    # Print metrics and show plots (only once each)
    ClassifierVisualizer.print_classification_metrics(y_test, y_pred)
    ClassifierVisualizer.plot_confusion_matrix(y_test, y_pred)
    ClassifierVisualizer.plot_roc_curve(y_test, y_proba)

#to run use: python -m lib.deslib.tests.des.test_visualization
#run as a module