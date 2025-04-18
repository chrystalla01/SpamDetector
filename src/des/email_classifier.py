import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

import numpy as np
import faiss
from deslib.des.knora_e import KNORAE
from deslib.des.knora_u import KNORAU

from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.classifier.classifier_manager import ClassifierManager
from src.des.voting_mechanisms import apply_voting_mechanism
#from src.scripts.dataset_processor import embed_emails
from src.des.faiss_index_manager import FaissIndexManager

def load_training_data():
    """
    Load training data from the database.
    
    Returns:
        tuple: (X_train, y_train) the training data and their labels
    """
    db_connection = EmbeddingsDatabaseConnection()
    
    return db_connection.get_all_vectors_labels()

def load_classifiers():
    """
    Load all available classifiers from the ClassifierManager.
    
    Returns:
        list: List of trained classifier objects
    """
    cm = ClassifierManager()
    classifiers = cm.get_all_classifiers()
    return classifiers

def nearest_oracle_selector(X_train, y_train, email_vector, knora_version, k):
    if knora_version == 'knora-e':
        kne = KNORAE(pool_classifiers=load_classifiers(), k=k)
        kne.fit(X_train, y_train)
        return kne
    elif knora_version == 'knora-u':
        knu = KNORAU(pool_classifiers=load_classifiers(), k=k)
        knu.fit(X_train, y_train)
        return knu
    else:
        raise ValueError(f"Invalid KNORA version: {knora_version}")

def classify_email(non_embedded_email, k=3, voting_mechanism='hard_vote', knora_version='knora-e'):
    """
    Classify an email as spam or ham using Dynamic Ensemble Selection with FAISS
    
    Args:
        non_embedded_email: The raw email text to be classified
        k: Number of nearest neighbors to consider for DES
        voting_mechanism: Voting mechanism to use on the selected classifiers' predictions
        knora_version: Version of KNORA to use ('knora-e' or 'knora-u')
        
    Returns:
        dict: Classification result with details
    """
    # Embed the email using the embedder from vectorizers.py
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
    
    classifiers = load_classifiers()
    if not classifiers:
        return {
            "classification": "unknown",
            "confidence": 0.0,
            "error": "No classifiers available"
        }
    
    # Prepare email vector as a numpy array (needed for FAISS)
    if not isinstance(email_vector, np.ndarray):
        email_vector = np.array(email_vector)
    
    if email_vector.ndim == 1:
        email_vector = email_vector.reshape(1, -1)
    
    index_manager = FaissIndexManager()
    
    try:
        index_manager.load_index()
    except FileNotFoundError:
        index_manager.create_index(X_train)
    
    # Get the appropriate KNORA selector based on the inputted version
    try:
        knora_selector = nearest_oracle_selector(X_train, y_train, email_vector, knora_version, k=k)
    except ValueError as e:
        return {
            "classification": "unknown",
            "confidence": 0.0,
            "error": str(e)
        }
    
    # Override the k-neighbors function with FAISS results
    knora_selector._get_region_competence = lambda query: index_manager.search(query, knora_selector.k)
    
    # Selects classifiers for the specific email
    selected_indices = knora_selector.select(email_vector)
    
    # Use all classifiers if no DES was selected
    if len(selected_indices) == 0:
        selected_indices = list(range(len(classifiers)))
    
    # Predictions from all classifiers
    all_predictions = []
    for clf in classifiers:
        pred = clf.predict(email_vector)[0]
        all_predictions.append(pred)
    
    # Predictions from selected classifiers for voting
    selected_predictions = [all_predictions[i] for i in selected_indices]
    
    final_pred, confidence = apply_voting_mechanism(selected_predictions, voting_mechanism=voting_mechanism)
    
    # Convert numeric prediction to label
    if final_pred == 0:
        label = "ham"
    elif final_pred == 1:
        label = 'spam'
            
    return label