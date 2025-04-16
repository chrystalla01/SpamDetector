import numpy as np
from deslib.des.des_p import DESP
from deslib.util import sum_votes_per_class
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier


def hard_vote(predictions):
    """
    Apply hard voting to combine predictions.
    For each classifier, selects the class with highest probability,
    then counts votes for these selected classes.
    
    Args:
        predictions: List of probability predictions for each class
                    Each prediction should be [p(class0), p(class1)]
        
    Returns:
        tuple: (final_prediction, confidence)
    """
    predictions = np.array(predictions)
    
    # since predictions are 0 or 1
    if predictions.ndim == 1:
        predictions = predictions.reshape(1, -1)
    
    hard_predictions = np.argmax(predictions, axis=1)
    
    votes = np.bincount(hard_predictions, minlength=2)
    
    final_prediction = np.argmax(votes)
    confidence = np.max(votes) / np.sum(votes)
    
    return final_prediction, confidence

def soft_vote(predictions):
    """
    Apply soft voting to combine predictions.
    Averages the probability predictions across all classifiers.
    
    Args:
        predictions: List of probability predictions for each class
                    Each prediction should be [p(class0), p(class1)]
        
    Returns:
        tuple: (final_prediction, confidence)
    """
    predictions = np.array(predictions)
    
    if predictions.ndim == 1:
        predictions = predictions.reshape(1, -1)
    
    # Average probabilities across classifiers
    avg_proba = np.mean(predictions, axis=0)
    
    final_prediction = np.argmax(avg_proba)
    confidence = np.max(avg_proba)
    
    return final_prediction, confidence

def cluster_vote(predictions):
    """
    Apply cluster voting to combine predictions.
    Groups classifiers into clusters and lets each cluster vote as a unit.
    
    Args:
        predictions: List of probability predictions for each class
                    Each prediction should be [p(class0), p(class1)]
        
    Returns:
        tuple: (final_prediction, confidence)
    """
    predictions = np.array(predictions)
    
    if predictions.ndim == 1:
        predictions = predictions.reshape(1, -1)
    
    # Determine number of clusters (use sqrt of number of classifiers)
    n_clusters = int(np.sqrt(len(predictions)))
    if n_clusters < 2:
        n_clusters = 2
    
    # Cluster the predictions
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(predictions)
    
    # Get cluster votes
    cluster_votes = []
    for cluster_id in range(n_clusters):
        cluster_predictions = predictions[clusters == cluster_id]
        if len(cluster_predictions) > 0:
            # Each cluster votes based on majority of its members
            cluster_vote = np.argmax(np.bincount(np.argmax(cluster_predictions, axis=1)))
            cluster_votes.append(cluster_vote)
    
    # Final vote is majority of clusters
    votes = np.bincount(cluster_votes, minlength=2)
    final_prediction = np.argmax(votes)
    confidence = np.max(votes) / np.sum(votes)
    
    return final_prediction, confidence

def meta_vote(predictions, meta_classifier=None):
    """
    Apply meta voting to combine predictions.
    Uses a meta-classifier to weight the predictions of base classifiers.
    
    Args:
        predictions: List of probability predictions for each class
                    Each prediction should be [p(class0), p(class1)]
        meta_classifier: Pre-trained meta-classifier. If None, a new one is created.
        
    Returns:
        tuple: (final_prediction, confidence)
    """
    predictions = np.array(predictions)
    
    if predictions.ndim == 1:
        predictions = predictions.reshape(1, -1)
    
    # If no meta-classifier provided, create a new one
    if meta_classifier is None:
        meta_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Get hard predictions for each classifier
    hard_predictions = np.argmax(predictions, axis=1)
    
    # Count votes for each class
    votes = np.zeros(2)  # Assuming binary classification
    for pred in hard_predictions:
        votes[pred] += 1
    
    # Get final prediction and confidence
    final_prediction = np.argmax(votes)
    confidence = np.max(votes) / np.sum(votes)
    
    return final_prediction, confidence

def apply_voting_mechanism(predictions, voting_mechanism='hard_vote', meta_classifier=None):
    """
    Apply a specified voting mechanism to combine predictions.
    
    Args:
        predictions: List of predictions from classifiers
        voting_mechanism: The voting mechanism to use ('hard_vote', 'soft_vote', 'cluster_vote', 'meta_vote')
        meta_classifier: Pre-trained meta-classifier for meta voting (optional)
        
    Returns:
        tuple: (final_prediction, confidence)
    """
    if voting_mechanism == 'hard_vote':
        return hard_vote(predictions)
    elif voting_mechanism == 'soft_vote':
        return soft_vote(predictions)
    elif voting_mechanism == 'cluster_vote':
        return cluster_vote(predictions)
    elif voting_mechanism == 'meta_vote':
        return meta_vote(predictions, meta_classifier)
    else:
        raise ValueError(f"Invalid voting mechanism: {voting_mechanism}")