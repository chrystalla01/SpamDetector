import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

import numpy as np
import gdown
from lib.deslib.des.knora_e import KNORAE
from lib.deslib.des.knora_u import KNORAU
from lib.deslib.util.faiss_knn_wrapper import FaissKNNClassifier
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.classifier.classifier_manager import ClassifierManager
from src.util.debug import Log
from src.des.anomaly_detector import AnomalyDetector

# Google Drive file IDs for FAISS indices
FAISS_INDICES = {
    'e_2': '1WgTfKr_dMakXPIuXxNle4BGGrsnZ5vqz',
    'brute_2': '19zuPp1ymwqF8NcdhDBCqv9c8LnXuxuQ6',
}   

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
    log_reg =  ClassifierManager().get_classifier("LogisticRegression")
    gbm = ClassifierManager().get_classifier("LightGBM")
    
    
    # TODO remove this once  rule-based is ready
    return {log_reg, gbm}

def download_faiss_index(knora_version, k):
    """
    Downloads a FAISS index from Google Drive if it doesn't exist locally.
    
    Args:
        knora_version: The KNORA version (e.g. 'knora-e')
        k: The k value for nearest neighbors
        
    Returns:
        str: Path to the index file
    """
    # Set up index path
    index_dir = os.path.join(os.path.dirname(__file__), 'faiss_indices')
    os.makedirs(index_dir, exist_ok=True)
    
    # Ensure format is correct
    version_key = knora_version.replace('knora-', '')
    index_key = f"{version_key}_{k}"
    index_path = os.path.join(index_dir, f'email_classifier_{knora_version}_{k}.index')
    
    # Download from gdrive if needed
    if not os.path.exists(index_path):
        if index_key in FAISS_INDICES:
            Log().info(f"Downloading FAISS index for {index_key} from Google Drive...")
            print(f"\n[DEBUG] *** DOWNLOADING INDEX {index_key} FROM GOOGLE DRIVE ***")
            print(f"[DEBUG] File doesn't exist locally: {index_path}")
            print(f"[DEBUG] Using Google Drive ID: {FAISS_INDICES[index_key]}")
            url = f"https://drive.google.com/uc?id={FAISS_INDICES[index_key]}"
            download_success = gdown.download(url, index_path, quiet=False)
            print(f"[DEBUG] Download success: {download_success}")
            print(f"[DEBUG] File exists after download: {os.path.exists(index_path)}")
            print(f"[DEBUG] File size: {os.path.getsize(index_path) if os.path.exists(index_path) else 0} bytes\n")
        else:
            Log().info(f"No pre-built FAISS index found for {index_key}. Will build from scratch.")
            print(f"\n[DEBUG] *** NO PRE-BUILT INDEX FOUND FOR {index_key} ***")
            print(f"[DEBUG] Will build from scratch during knora.fit() call")
    else:
        print(f"[DEBUG] Using existing local index: {index_path}")
    
    return index_path

def classify_email(non_embedded_email, k=3, voting_mechanism='hard', knora_version='knora-e', use_anomaly_detection=True, distance_threshold=1.0):
    """
    Classify an email as spam or ham using Dynamic Ensemble Selection with FAISS for the nearest neighbors
    
    Args:
        non_embedded_email: The raw email text to be classified
        k: Number of nearest neighbors to consider for KNORA selection and voting (must be > 1)
        voting_mechanism: Voting mechanism to use on the selected classifiers' predictions
        knora_version: Version of KNORA to use ('knora-e' or 'knora-u')
        use_anomaly_detection: Whether to use anomaly detection for BERT fallback
        distance_threshold: Distance threshold for anomaly detection
        
    Returns:
        str: Classification result ('ham' or 'spam')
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
        return "unknown"
    
    # Download FAISS index if needed and get the path
    index_path = download_faiss_index(knora_version, k)
    
    # Check for anomaly and use BERT if needed
    anomaly_detector = None
    if use_anomaly_detection:
        try:
            anomaly_detector = AnomalyDetector(distance_threshold=distance_threshold)
            anomaly_detector.load_index(index_path)
            
            anomaly_score = anomaly_detector.get_distance_to_nearest(email_vector)
            print(f"Anomaly score: {anomaly_score}")
            
            if anomaly_detector.is_anomaly(email_vector):
                Log().info("Anomaly detected, using BERT fallback", __name__)
                # Use BERT classifier
                from src.classifier.implementations.BERT.BERT import BertClassifier
                bert_classifier = BertClassifier()
                bert_classifier.load()
                
                prediction = bert_classifier.predict([non_embedded_email])
                if prediction[0] == 0:
                    return "ham"
                elif prediction[0] == 1:
                    return "spam"
                else:
                    return "unknown"
                    
        except Exception as e:
            Log().warning(f"Anomaly detection failed: {e}. Using normal classification.", __name__)
    
    # Normal DES classification
    # Load and prepare classifiers
    classifiers = load_classifiers()
    #fitted_classifiers = []
    #for name, clf in classifiers.items():
    #    if not clf.__sklearn_is_fitted__():
    #        clf.fit(X_train, y_train)
    #    fitted_classifiers.append(clf)
    
    #if len(fitted_classifiers) < 2:
    #    raise ValueError(f"Need at least 2 classifiers for KNORA but only have {len(fitted_classifiers)}")
    
    # Create the appropriate KNORA classifier with our configured FAISS KNN
    if knora_version == 'knora-e':
        knora = KNORAE(
            pool_classifiers=classifiers,
            k=k,
            knn_classifier='faiss',
            voting=voting_mechanism,
            knn_options={'index_file_path': index_path}
        )
    else:
        knora = KNORAU(
            pool_classifiers=classifiers,
            k=k,
            knn_classifier='faiss',
            voting=voting_mechanism,
            knn_options={'index_file_path': index_path}
        )
    
    # Fit the classifier
    knora.fit(X_train, y_train)
    
    # Get prediction
    #pred = knora.predict()
    pred = knora.predict(email_vector.reshape(1, -1))
    Log().debug(f"DES Prediction : {pred}")
    
    # Convert numeric prediction to email label
    if pred[0] == 0:
        label = "ham"
    else:
        label = 'spam'
    
    return label