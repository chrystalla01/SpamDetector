import gc
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

from typing import Any, List

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.classifier.implementations.MetaClassifier.MetaClassifier import MetaClassifier
from src.database.metaclassifier_features_db_connection import MetaclassifierFeaturesDatabaseConnection
from src.util.debug import Log


def _train_test_split(X : List[Any] | np.ndarray, y : List[Any] | np.ndarray) -> tuple[Any, Any, Any, Any]:
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=99, shuffle=True, train_size=0.8
    )
    return X_train, X_test, y_train, y_test

def load_metavoter_data():
    _metavoter_db = MetaclassifierFeaturesDatabaseConnection()
    Log().info("Loading data...")
    
    X_all, y_all = _metavoter_db.get_all_feature_vectors_labels()
    X_train, X_test, y_train, y_test = _train_test_split(X_all, y_all)

    # Convert to dense numpy arrays
    X_all = np.asarray(X_all)
    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)

    y_all = np.asarray(y_all)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    
    return X_all, X_train, X_test, y_all, y_train, y_test

def load_sbert_data():
    
    X_all, y_all = EmbeddingsDatabaseConnection().get_all_sbert_vectors_labels()
    X_train, X_test, y_train, y_test = _train_test_split(X_all, y_all)

    # Convert to dense numpy arrays
    X_all = np.asarray(X_all)
    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)

    y_all = np.asarray(y_all)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    
    return X_all, X_train, X_test, y_all, y_train, y_test

def tsne_sbert():
    from sklearn.manifold import TSNE
    
    X_all, X_train, X_test, y_all, y_train, y_test = load_sbert_data()

    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, random_state=42)
    X_tsne = tsne.fit_transform(X_all)

    plt.figure(figsize=(8, 6))
    plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_all, cmap='coolwarm', alpha=0.7)
    plt.title("t-SNE of Meta-Features")
    plt.colorbar(label="Class")
    plt.show()
    
    gc.collect()
    
def pca_metavoter():
    
    X_all, X_train, X_test, y_all, y_train, y_test = load_metavoter_data()

    
    X_reduced = PCA(n_components=2).fit_transform(X_all)
    plt.scatter(X_reduced[:,0], X_reduced[:,1], c=y_all)
    plt.title("Meta-feature distribution")
    plt.show()
    
    gc.collect()
    
def tsne_metavoter():
    from sklearn.manifold import TSNE

    X_all, X_train, X_test, y_all, y_train, y_test = load_metavoter_data()

    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, random_state=42)
    X_tsne = tsne.fit_transform(X_all)

    plt.figure(figsize=(8, 6))
    plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_all, cmap='coolwarm', alpha=0.7)
    plt.title("t-SNE of Meta-Features")
    plt.colorbar(label="Class")
    plt.show()
    
    gc.collect()
    
def class_split_per_feature_metavoter():
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    
    X_all, X_train, X_test, y_all, y_train, y_test = load_metavoter_data()

    df = pd.DataFrame(X_all)
    df['label'] = y_all

    for col in df.columns[:-1]:
        sns.boxplot(x='label', y=col, data=df)
        plt.title(f'Feature {col} by Class')
        plt.show()
    
def sbert_des_ensemble_region_of_competence():
    pass

def sbert_classifier_region_of_competence():
    import numpy as np
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    import seaborn as sns
    from src.classifier.implementations.LightGBM.LightGBM import LightGBM
    from src.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
    from src.classifier.implementations.NaiveBayes.NaiveBayes import NaiveBayes
    from src.classifier.implementations.QDA.QDA import QDA
    from src.classifier.implementations.MLP.MLP import MLP
    from src.classifier.implementations.XGBoost.XGBoost import XGBoost
    from src.classifier.implementations.SVM.SVM import SVM
    from src.classifier.implementations.RandomForest.RandomForest import RandomForest
    #from src.classifier.implementations.OneClassSVM.OneClassSVM import OneClassSVM
    from src.classifier.implementations.BERT.BERT import BertClassifier
    #from src.classifier.implementations.LSTM.LSTM import LSTMClassifier
    from src.classifier.implementations.LinkSourceAnalyzer.LinkSourceAnalyzer import RuleBasedLinkClassifier
    from src.classifier.implementations.RuleBased.RuleBased import RuleBased
    from src.classifier.implementations.ExtraTrees.ExtraTrees import ExtraTrees
    from src.database.data_split_database_connection import DataSplitDatabaseConnection

    Log().info("Loading data...")
    X, y = DataSplitDatabaseConnection().get_classifier_pool_vectors_labels()

    classifiers = {
        'LogisticRegression': LogisticRegression().load(),
        'LightGBM': LightGBM().load(),
        'QDA': QDA().load(),
        'NaiveBayes': NaiveBayes().load(),
        'XGBoost' : XGBoost().load(),
        'MLP' : MLP().load(),
        'SVM' : SVM().load(),
        'RandomForest' : RandomForest().load(),
        'ExtraTrees' : ExtraTrees().load()
        #'BERT' : BertClassifier().load(),
        #'LSTM' : LSTMClassifier().load(),
        #'RuleBased' : RuleBased().load(),
        #'RuleBasedLink' : RuleBasedLinkClassifier().load()
    }

    classifier_correctness = {}
    correct_counts = np.zeros(len(X), dtype=int)

    for clf_name, clf in classifiers.items():
        Log().info(f"Gathering correctness on {clf_name}...")
        idx, correct = clf.get_prediction_tuples()  
        classifier_correctness[clf_name] = correct
        correct = np.array(correct)
        #Log().info(f"{correct[0:2]}")
        correct_counts += (correct == 1)
        #Log().info(f"{correct_counts[:4]}")

    Log().info("Getting TSNE features....")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)

    # Plot for each classifier
    Log().info("Plotting per-classifier correctness...")
    for clf_name, correctness in classifier_correctness.items():
        plt.figure(figsize=(6, 5))
        sns.scatterplot(
            x=X_tsne[:, 0], y=X_tsne[:, 1],
            hue=correctness,
            palette={1: 'green', 0: 'red'},
            legend='full',
            alpha=0.6
        )
        plt.title(f'Competence Region for {clf_name}')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend(title='Prediction Correctness', labels=['Correct', 'Incorrect'])
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    Log().info("Plotting all classifier agreement heatmap...")

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        X_tsne[:, 0], X_tsne[:, 1],
        c=correct_counts,
        cmap="blues",
        s=10,
        alpha=0.8
    )

    cbar = plt.colorbar(scatter)
    cbar.set_label('Number of classifiers correct')

    plt.title('Classifier Correctness Heatmap (t-SNE space)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
if __name__ == "__main__":
    #tsne_sbert()
    #class_split_per_feature_metavoter()
    sbert_classifier_region_of_competence()
    #pca_metavoter()
    #tsne_metavoter()