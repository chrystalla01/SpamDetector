

from typing import List
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.util.debug import Log
from spam_detector.vectorizers.vectorizers import CountVectorizer, TfidfNgramVectorizer


def train_tfidf(X : List):
    TfidfNgramVectorizer().fit(X)
    
def train_count(X : List):
    CountVectorizer().fit(X)

if __name__ == "__main__":
    X, y = EmbeddingsDatabaseConnection().get_all_strings_labels()
    train_tfidf(X)
    Log().info("Fit TFIDF vectorizer.")
    
    train_count(X)
    Log().info("Fit Count vectorizer.")