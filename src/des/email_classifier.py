import numpy as np
import faiss
from deslib.des.knora_e import KNORAE
from deslib.des.knora_u import KNORAU

from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.classifier.classifier_manager import ClassifierManager
from src.des.voting_mechanisms import apply_voting_mechanism
from src.scripts.dataset_processor import embed_emails

def load_training_data():
    """
    Load training data from the database.
    
    Returns:
        tuple: (X_train, y_train) the training data and their labels
    """
    db_connection = EmbeddingsDatabaseConnection()
    train_data = db_connection.get_all_training_embeddings()
    
    if not train_data or len(train_data) == 0:
        return None, None
    
    X_train = np.array([item['embedding'] for item in train_data])
    y_train = np.array([item['label'] for item in train_data])
    
    return X_train, y_train

def load_classifiers():
    """
    Load all available classifiers from the ClassifierManager.
    
    Returns:
        list: List of trained classifier objects
    """
    cm = ClassifierManager()
    classifiers = cm.get_all_classifiers()
    return classifiers

def create_faiss_index(X_train):
    """
    Create a FAISS index for nearest neighbor search for all training data
    
    Args:
        X_train: Training feature vectors
        
    Returns:
        faiss.Index: Configured FAISS index
    """
    # We need the dimension of the training data to create the FAISS index
    dimension = X_train.shape[1]
    
    # Creates Euclidean distance index
    index = faiss.IndexFlatL2(dimension)
    
    index.add(X_train.astype(np.float32))
    
    return index


def nearest_oracle_selector(X_train, y_train, email_vector, knora_version, k):

    #TODO enter additional knora versions here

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
    # !! k is the number of nearest neighbors to consider for DES. Default can be changed here or function call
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
    # Embed the email using the embedder from dataset_processor
    # email_vector = embed_emails([non_embedded_email])[0] 

    def local_embedding(email_input):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode(email_input)
    
    email_vector = local_embedding(non_embedded_email)
 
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
    
    # If the email vector is a 1D array, reshape it to a 2D array
    if email_vector.ndim == 1:
        email_vector = email_vector.reshape(1, -1)
    
    faiss_index = create_faiss_index(X_train)
    
    # Get the appropriate KNORA selector based on the inputted version
    try:
        knora_selector = nearest_oracle_selector(X_train, y_train, email_vector, knora_version, k=k)
    except ValueError as e:
        return {
            "classification": "unknown",
            "confidence": 0.0,
            "error": str(e)
        }
    
    # Function that returns the k-nearest neighbors for a given query using FAISS
    def faiss_kneighbors(query, n_neighbors):
        distances, indices = faiss_index.search(query.astype(np.float32), n_neighbors)
        return distances, indices
    
    # Override the k-neighbors function with FAISS results
    knora_selector._get_region_competence = lambda query: faiss_kneighbors(query, knora_selector.k)
    
    # Selects classifiers for the specific email
    selected_indices = knora_selector.select(email_vector)
    
    # !! we use all classifiers if no DES was selected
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
    
    # Convert numeric prediction to label (idk is this is needed since we already store it in the db numerically)
    if final_pred == 0:
        label = "ham"
    elif final_pred == 1:
        label = 'spam'
    else:
        label = "unknown"
            
    '''
    result = {
        "classification": label,
        "confidence": confidence,
        "total_classifiers": len(classifiers),
        "selected_classifiers": len(selected_indices),
        "des_method": knora_version.upper()
    }

    '''
    
    return label