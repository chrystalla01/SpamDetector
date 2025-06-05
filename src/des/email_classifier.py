import sys
import os

import psutil
from sklearn.naive_bayes import MultinomialNB

from src.database.data_split_database_connection import DataSplitDatabaseConnection

sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

import faiss
import numpy as np
import gdown 
from lib.deslib.des.knora_e import KNORAE
from lib.deslib.des.knora_u import KNORAU
from lib.deslib.des.knora_bi import KNORABI
from lib.deslib.des.meta_des import METADES
from lib.deslib.util.faiss_knn_wrapper import FaissKNNClassifier
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.classifier.classifier_manager import ClassifierManager
from src.classifier.implementations.LightGBM.LightGBM import LightGBM
from src.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from src.classifier.implementations.NaiveBayes.NaiveBayes import NaiveBayes
from src.util.debug import Log
from src.des.anomaly_detector import AnomalyDetector

#Google Drive file IDs 
FAISS_INDICES = {
    'e_2': '1WgTfKr_dMakXPIuXxNle4BGGrsnZ5vqz',
    'brute_2': '19zuPp1ymwqF8NcdhDBCqv9c8LnXuxuQ6',
    'metades_5': '12yzlwoZcs9t8nstMWKF24Izw54x2MVBU',
    'bi_3': '1jQpvE8ZPX7cdZMr5EZ93cx8u7lmB3Ie2'

}   

def load_training_data():
    """
    Load training data from the database.
    
    Returns:
        tuple: (X_train, y_train) the training data and their labels
    """
    db_connection = DataSplitDatabaseConnection()
    
    return db_connection.get_dsel_strings_labels()

def load_albert():
    """
    Load ALBERT classifier using the existing BertClassifier class.
    
    Returns:
        Loaded ALBERT classifier instance that's compatible with sklearn interface
    """
    try:
        from src.classifier.implementations.BERT.BERT import BertClassifier
        
        # Create and load the classifier using the existing implementation
        albert_classifier = BertClassifier()
        albert_classifier.load()
        Log().info("ALBERT classifier loaded successfully")
        return albert_classifier
        
    except ImportError as e:
        Log().warning(f"BERT dependencies not available: {e}. Skipping ALBERT classifier.")
        return None
    except Exception as e:
        Log().warning(f"Failed to load ALBERT classifier: {e}. Skipping ALBERT.")
        return None

def load_classifiers():
    """
    Load all available classifiers from the ClassifierManager.
    
    Returns:
        dict: Dictionary of trained classifier objects
    """
    classifiers = {
        "LightGBM": LightGBM().load(),
        "NaiveBayes": NaiveBayes().load(),
        "LogisticRegression": LogisticRegression().load()
    }
    
    albert = load_albert()
    if albert is not None:
        classifiers["ALBERT"] = albert
        Log().info("Added ALBERT classifier to the pool")
    
    return classifiers

def download_faiss_index(des_version, k):
    """
    Downloads a FAISS index from Google Drive if it doesn't exist locally.
    
    
    Args:
        des_version: The DES version (e.g. 'knora-e', 'knora-u')
        k: The k value for nearest neighbors
        
    Returns:
        str: Path to the index file, or None for METADES
    """

        
    # Set up index path
    index_dir = os.path.join(os.path.dirname(__file__), 'faiss_indices')
    os.makedirs(index_dir, exist_ok=True)
    
    # Ensure format is correct
    version_key = des_version.replace('knora-', '')
    index_key = f"{version_key}_{k}"


    index_path = os.path.join(index_dir, f'email_classifier_{des_version}_{k}.index')
    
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
            print(f"[DEBUG] Will build from scratch during classifier.fit() call")
    else:
        print(f"[DEBUG] Using existing local index: {index_path}")
    
    return index_path

def classify_email(non_embedded_email, k=3, voting_mechanism='hard', des_version='knora-e', use_anomaly_detection=False, distance_threshold=0.5):
    """
    Classify an email as spam or ham using Dynamic Ensemble Selection with FAISS for the nearest neighbors
    
    Args:
        non_embedded_email: The raw email text to be classified
        k: Number of nearest neighbors to consider for DES selection and voting (must be > 1)
        voting_mechanism: Voting mechanism to use on the selected classifiers' predictions
        des_version: Version of DES to use ('knora-e', 'knora-u', or 'metades')
        use_anomaly_detection: Whether to use anomaly detection for BERT fallback
        distance_threshold: Distance threshold for anomaly detection
        
    Returns:
        str: Classification result ('ham' or 'spam')
    """
    # Ensure k is at least 2
    if k < 2:
        k = 2
        print(f"Warning: k must be > 1 for {des_version} -> setting k to 2.")
    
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
    
    # Download FAISS index for KNORA methods (returns None for METADES)
    index_path = download_faiss_index(des_version, k)
    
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
                
                prediction = bert_classifier.predict(non_embedded_email)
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
    fitted_classifiers = []
    for name, clf in classifiers.items():
       if not clf.__sklearn_is_fitted__():
           clf.fit(X_train, y_train)
       fitted_classifiers.append(clf)
    
    if len(fitted_classifiers) < 2:
        raise ValueError(f"Need at least 2 classifiers for DES but only have {len(fitted_classifiers)}")
    
    # Create the appropriate DES classifier
    if des_version == 'knora-e':
        # KNORA-E with FAISS index from Google Drive
        des_classifier = KNORAE(
            pool_classifiers=fitted_classifiers,
            k=k,
            knn_classifier='faiss',
            voting=voting_mechanism,
            knn_options={'index_file_path': index_path}
        )
    elif des_version == 'knora-u':
        # KNORA-U with FAISS index from Google Drive
        des_classifier = KNORAU(
            pool_classifiers=fitted_classifiers,
            k=k,
            knn_classifier='faiss',
            voting=voting_mechanism,
            knn_options={'index_file_path': index_path}
        )
    elif des_version == 'knora-bi':
        des_classifier = KNORABI(
            pool_classifiers=fitted_classifiers,
            k=k,
            knn_classifier='faiss',
            voting=voting_mechanism,
            knn_options={'index_file_path': index_path}
        )
    elif des_version == 'metades':
        des_classifier = METADES(
            pool_classifiers=fitted_classifiers,
            k=k,
            knn_classifier='faiss',
            knn_options={'index_file_path': index_path},
            meta_classifier=None,
            mode='selection'  
        )
    else:
        raise ValueError(f"Unsupported DES version: {des_version}. Use 'knora-e', 'knora-u', or 'metades'")

    # Fit the classifier
    des_classifier.fit(X_train, y_train)
    
    # Get prediction
    pred = des_classifier.predict(non_embedded_email)
    
    # Convert numeric prediction to email label
    if pred[0] == 0:
        label = "ham"
    else:
        label = 'spam'
    
    return label

# if __name__ == "__main__":
    
#     # Load training data
#     X_train, y_train = EmbeddingsDatabaseConnection().get_all_sbert_vectors_labels()

   
#     index_path = os.path.join('src/des/faiss_indices', 'email_classifier_knora-bi_3.index')

 
#     knn = FaissKNNClassifier(
#         n_neighbors=3,
#         algorithm='brute',
#         index_file_path=index_path
#     )
#     knn.fit(X_train, y_train)

#     print(f"[INFO] FAISS index saved to: {index_path}")
