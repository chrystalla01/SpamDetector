# import sys
# import os
# sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

# import numpy as np
# import gdown
# from lib.deslib.des.knora_e import KNORAE
# from lib.deslib.des.knora_u import KNORAU
# from lib.deslib.util.faiss_knn_wrapper import FaissKNNClassifier
# from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
# from src.classifier.classifier_manager import ClassifierManager
# from src.util.debug import Log

# # Google Drive file IDs for FAISS indices
# FAISS_INDICES = {
#     'e_2': '1WgTfKr_dMakXPIuXxNle4BGGrsnZ5vqz',
#     'brute_2': '19zuPp1ymwqF8NcdhDBCqv9c8LnXuxuQ6',
# }   

# def load_training_data():
#     """
#     Load training data from the database.
    
#     Returns:
#         tuple: (X_train, y_train) the training data and their labels
#     """
#     db_connection = EmbeddingsDatabaseConnection()
    
#     return db_connection.get_all_sbert_vectors_labels()

# def load_classifiers():
#     """
#     Load all available classifiers from the ClassifierManager.
    
#     Returns:
#         list: List of trained classifier objects
#     """
#     cm = ClassifierManager()
#     classifiers = cm.get_all_classifiers()
#     # TODO remove this once  rule-based is ready
#     return {name: clf for name, clf in classifiers.items() if 'rule' not in name.lower()}

# def download_faiss_index(knora_version, k):
#     """
#     Downloads a FAISS index from Google Drive if it doesn't exist locally.
    
#     Args:
#         knora_version: The KNORA version (e.g. 'knora-e')
#         k: The k value for nearest neighbors
        
#     Returns:
#         str: Path to the index file
#     """
#     # Set up index path
#     index_dir = os.path.join(os.path.dirname(__file__), 'faiss_indices')
#     os.makedirs(index_dir, exist_ok=True)
    
#     # Ensure format is correct
#     version_key = knora_version.replace('knora-', '')
#     index_key = f"{version_key}_{k}"
#     index_path = os.path.join(index_dir, f'email_classifier_{knora_version}_{k}.index')
    
#     # Download from gdrive if needed
#     if not os.path.exists(index_path):
#         if index_key in FAISS_INDICES:
#             Log().info(f"Downloading FAISS index for {index_key} from Google Drive...", __name__)
#             print(f"\n[DEBUG] *** DOWNLOADING INDEX {index_key} FROM GOOGLE DRIVE ***")
#             print(f"[DEBUG] File doesn't exist locally: {index_path}")
#             print(f"[DEBUG] Using Google Drive ID: {FAISS_INDICES[index_key]}")
#             url = f"https://drive.google.com/uc?id={FAISS_INDICES[index_key]}"
#             download_success = gdown.download(url, index_path, quiet=False)
#             print(f"[DEBUG] Download success: {download_success}")
#             print(f"[DEBUG] File exists after download: {os.path.exists(index_path)}")
#             print(f"[DEBUG] File size: {os.path.getsize(index_path) if os.path.exists(index_path) else 0} bytes\n")
#         else:
#             Log().info(f"No pre-built FAISS index found for {index_key}. Will build from scratch.", __name__)
#             print(f"\n[DEBUG] *** NO PRE-BUILT INDEX FOUND FOR {index_key} ***")
#             print(f"[DEBUG] Will build from scratch during knora.fit() call")
#     else:
#         print(f"[DEBUG] Using existing local index: {index_path}")
    
#     return index_path

# def classify_email(non_embedded_email, k=3, voting_mechanism='hard', knora_version='knora-e'):
#     """
#     Classify an email as spam or ham using Dynamic Ensemble Selection with FAISS for the nearest neighbors
    
#     Args:
#         non_embedded_email: The raw email text to be classified
#         k: Number of nearest neighbors to consider for KNORA selection and voting (must be > 1)
#         voting_mechanism: Voting mechanism to use on the selected classifiers' predictions
#         knora_version: Version of KNORA to use ('knora-e' or 'knora-u')
        
#     Returns:
#         dict: Classification result with details
#     """
#     # Ensure k is at least 2
#     if k < 2:
#         k = 2
#         print("Warning: k must be > 1 for KNORA -> setting k to 2.")
    
#     # Embed the email using SBERT
#     from src.vectorizer.vectorizers import SBertEmbedder
#     vectorizer = SBertEmbedder()
#     email_vector = vectorizer.vectorize(non_embedded_email)
 
#     X_train, y_train = load_training_data()
#     if X_train is None or y_train is None:
#         return {
#             "classification": "unknown",
#             "confidence": 0.0,
#             "error": "No training data available"
#         }
    
#     # Download FAISS index if needed and get the path
#     index_path = download_faiss_index(knora_version, k)
    
#     # Load and prepare classifiers
#     classifiers = load_classifiers()
#     fitted_classifiers = []
#     for name, clf in classifiers.items():
#         if not clf.__sklearn_is_fitted__():
#             clf.fit(X_train, y_train)
#         fitted_classifiers.append(clf)
    
#     if len(fitted_classifiers) < 2:
#         raise ValueError(f"Need at least 2 classifiers for KNORA but only have {len(fitted_classifiers)}")
    
#     # Create the appropriate KNORA classifier with our configured FAISS KNN
#     if knora_version == 'knora-e':
#         knora = KNORAE(
#             pool_classifiers=fitted_classifiers,
#             k=k,
#             knn_classifier='faiss',
#             voting=voting_mechanism,
#             knn_options={'index_file_path': index_path}
#         )
#     else:
#         knora = KNORAU(
#             pool_classifiers=fitted_classifiers,
#             k=k,
#             knn_classifier='faiss',
#             voting=voting_mechanism,
#             knn_options={'index_file_path': index_path}
#         )
    
#     # Fit the classifier
#     knora.fit(X_train, y_train)
    
#     # Get prediction
#     pred = knora.predict(email_vector.reshape(1, -1))
    
#     # Convert numeric prediction to email label
#     if pred[0] == 0:
#         label = "ham"
#     elif pred[0] == 1:
#         label = 'spam'
    
#     return label
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

import numpy as np
import gdown 
from lib.deslib.des.knora_e import KNORAE
from lib.deslib.des.knora_u import KNORAU
from deslib.des.meta_des import METADES
from lib.deslib.util.faiss_knn_wrapper import FaissKNNClassifier
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.classifier.classifier_manager import ClassifierManager
from src.util.debug import Log

#Google Drive file IDs for KNORA indices only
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
    cm = ClassifierManager()
    classifiers = cm.get_all_classifiers()
    # TODO remove this once rule-based is ready
    return {name: clf for name, clf in classifiers.items() if 'rule' not in name.lower()}

def download_faiss_index(des_version, k):
    """
    Downloads a FAISS index from Google Drive if it doesn't exist locally.
    Only for KNORA methods - METADES will use on-the-fly indices.
    
    Args:
        des_version: The DES version (e.g. 'knora-e', 'knora-u')
        k: The k value for nearest neighbors
        
    Returns:
        str: Path to the index file, or None for METADES
    """
    # Skip index download for METADES
    if des_version == 'metades':
        return None
        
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
            Log().info(f"Downloading FAISS index for {index_key} from Google Drive...", __name__)
            print(f"\n[DEBUG] *** DOWNLOADING INDEX {index_key} FROM GOOGLE DRIVE ***")
            print(f"[DEBUG] File doesn't exist locally: {index_path}")
            print(f"[DEBUG] Using Google Drive ID: {FAISS_INDICES[index_key]}")
            url = f"https://drive.google.com/uc?id={FAISS_INDICES[index_key]}"
            download_success = gdown.download(url, index_path, quiet=False)
            print(f"[DEBUG] Download success: {download_success}")
            print(f"[DEBUG] File exists after download: {os.path.exists(index_path)}")
            print(f"[DEBUG] File size: {os.path.getsize(index_path) if os.path.exists(index_path) else 0} bytes\n")
        else:
            Log().info(f"No pre-built FAISS index found for {index_key}. Will build from scratch.", __name__)
            print(f"\n[DEBUG] *** NO PRE-BUILT INDEX FOUND FOR {index_key} ***")
            print(f"[DEBUG] Will build from scratch during classifier.fit() call")
    else:
        print(f"[DEBUG] Using existing local index: {index_path}")
    
    return index_path

def classify_email(non_embedded_email, k=3, voting_mechanism='hard', des_version='knora-e'):
    """
    Classify an email as spam or ham using Dynamic Ensemble Selection with FAISS for the nearest neighbors
    
    Args:
        non_embedded_email: The raw email text to be classified
        k: Number of nearest neighbors to consider for DES selection and voting (must be > 1)
        voting_mechanism: Voting mechanism to use on the selected classifiers' predictions
        des_version: Version of DES to use ('knora-e', 'knora-u', or 'metades')
        
    Returns:
        dict: Classification result with details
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
    elif des_version == 'metades':
        # METADES with on-the-fly FAISS index
        print("\n[DEBUG] Using METADES with on-the-fly FAISS index")
        des_classifier = METADES(
            pool_classifiers=fitted_classifiers,
            k=k,
            knn_classifier='faiss',
           
            meta_classifier=None,  # Uses default meta classifier
            mode='selection'       # 'selection' or 'weighting'
        )
    else:
        raise ValueError(f"Unsupported DES version: {des_version}. Use 'knora-e', 'knora-u', or 'metades'")

    # Fit the classifier
    des_classifier.fit(X_train, y_train)
    
    # Get prediction
    pred = des_classifier.predict(email_vector.reshape(1, -1))
    
    # Convert numeric prediction to email label
    if pred[0] == 0:
        label = "ham"
    elif pred[0] == 1:
        label = 'spam'
    
    return label