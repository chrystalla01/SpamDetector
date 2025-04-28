import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

import numpy as np
from lib.deslib.des.knora_e import KNORAE
from lib.deslib.des.knora_u import KNORAU
from lib.deslib.util.faiss_knn_wrapper import FaissKNNClassifier
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.classifier.classifier_manager import ClassifierManager

def load_training_data():
    """
    Load training data from the database.
    
    Returns:
        tuple: (X_train, y_train) the training data and their labels
    """
    db_connection = EmbeddingsDatabaseConnection()
    
    return db_connection.get_all_sbert_vectors_labels()

def load_classifiers():
    """
    Load all available classifiers from the ClassifierManager.
    
    Returns:
        list: List of trained classifier objects
    """
    cm = ClassifierManager()
    classifiers = cm.get_all_classifiers()
    # TODO remove this once  rule-based is ready
    return {name: clf for name, clf in classifiers.items() if 'rule' not in name.lower()}

def classify_email(non_embedded_email, k=3, voting_mechanism='hard', knora_version='knora-e'):
    """
    Classify an email as spam or ham using Dynamic Ensemble Selection with FAISS for the nearest neighbors
    
    Args:
        non_embedded_email: The raw email text to be classified
        k: Number of nearest neighbors to consider for KNORA selection and voting (must be > 1)
        voting_mechanism: Voting mechanism to use on the selected classifiers' predictions
        knora_version: Version of KNORA to use ('knora-e' or 'knora-u')
        
    Returns:
        dict: Classification result with details
    """
    # Ensure k is at least 2
    if k < 2:
        k = 2
        print("Warning: k must be > 1 for KNORA -> setting k to 2.")
    
    # Embed the email using SBERT
    from src.vectorizer.vectorizers import SBertEmbedder
    vectorizer = SBertEmbedder()
    email_vector = vectorizer.vectorize(non_embedded_email)
 
    X_train, y_train = load_training_data()
    if X_train is None or y_train is None:
        return {
            "classification": "unknown",
            "confidence": 0.0,
            "error": "No training data available"
        }
    
    # Set up index path
    index_dir = os.path.join(os.path.dirname(__file__), 'faiss_indices')
    os.makedirs(index_dir, exist_ok=True)
    index_path = os.path.join(index_dir, f'email_classifier_{knora_version}_{k}.index')
    
    # Load and prepare classifiers
    classifiers = load_classifiers()
    fitted_classifiers = []
    for name, clf in classifiers.items():
        if not clf.__sklearn_is_fitted__():
            clf.fit(X_train, y_train)
        fitted_classifiers.append(clf)
    
    if len(fitted_classifiers) < 2:
        raise ValueError(f"Need at least 2 classifiers for KNORA but only have {len(fitted_classifiers)}")
    
    # Create the appropriate KNORA classifier with FAISS KNN
    if knora_version == 'knora-e':
        knora = KNORAE(
            pool_classifiers=fitted_classifiers,
            k=k,
            knn_classifier='faiss',
            voting=voting_mechanism
        )
    else:
        knora = KNORAU(
            pool_classifiers=fitted_classifiers,
            k=k,
            knn_classifier='faiss',
            voting=voting_mechanism
        )
    
    # Fit the classifier
    knora.fit(X_train, y_train)
    
    # Get prediction
    pred = knora.predict(email_vector.reshape(1, -1))
    
    # Convert numeric prediction to email label
    if pred[0] == 0:
        label = "ham"
    elif pred[0] == 1:
        label = 'spam'
    
    return label