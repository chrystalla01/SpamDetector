import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "team15")))

from spam_detector.classifier.implementations.LinkSourceAnalyzer.LinkSourceAnalyzer import RuleBasedLinkClassifier
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
import numpy as np



if __name__ == "__main__":
    db = EmbeddingsDatabaseConnection()
    emails, labels = db.get_all_strings_labels()

    clf = RuleBasedLinkClassifier()
    preds = clf._predict(emails)  # pass list directly
    acc = np.mean(preds == np.array(labels))  # labels can stay as NumPy array

    print(f"RuleBasedLinkClassifier Accuracy: {acc:.4f}")
