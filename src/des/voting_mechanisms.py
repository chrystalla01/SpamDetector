import numpy as np
from deslib.des.des_p import DESP
from deslib.util import sum_votes_per_class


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

#TODO: implement cluster and meta voting
def cluster_vote(predictions):
    pass

def meta_vote(predictions):
    pass

def apply_voting_mechanism(predictions, voting_mechanism='hard_vote'):
    """
    Apply a specified voting mechanism to combine predictions.
    
    Args:
        predictions: List of predictions from classifiers
        voting_mechanism: The voting mechanism we plan to use ('hard_vote', 'soft_vote', 'cluster_vote', 'meta_vote')
        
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
        return meta_vote(predictions)
    else:
        raise ValueError(f"Invalid voting mechanism: {voting_mechanism}")