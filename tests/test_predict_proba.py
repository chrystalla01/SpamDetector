from spam_detector.classifier.implementations.LogisticRegression.LogisticRegression import LogisticRegression
from spam_detector.classifier.implementations.LightGBM.LightGBM import LightGBM
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.util.debug import Log

X, y = EmbeddingsDatabaseConnection().get_sbert_vectors_labels_in_range(lower_bound=44400, upper_bound=44500)

LogisticRegression = LogisticRegression().load()
LightGBM = LightGBM().load()

Log().debug(f"Log reg. : {LogisticRegression.predict_proba(X[1].reshape(1, -1))}")
Log().debug(f"LightGBM : {LightGBM.predict_proba(X[1].reshape(1, -1))}")
Log().debug("-------------")

Log().debug(f"Log reg. : {LogisticRegression.predict_proba(X[89].reshape(1, -1))}")
Log().debug(f"LightGBM : {LightGBM.predict_proba(X[89].reshape(1, -1))}")
Log().debug("-------------")

Log().debug(f"Log reg. : {LogisticRegression.predict_proba(X[15].reshape(1, -1))}")
Log().debug(f"LightGBM : {LightGBM.predict_proba(X[15].reshape(1, -1))}")
Log().debug("-------------")



