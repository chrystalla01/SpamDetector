import numpy as np
from sklearn.model_selection import train_test_split
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.vectorizers.vectorizers import CountVectorizer, TfidfNgramVectorizer
from imodels import RuleFitClassifier

from spam_detector.util.debug import Log

db_conn = EmbeddingsDatabaseConnection()

X, y = db_conn.get_all_strings_labels()

CountVectorizer().fit(X[:20000])

X_encoded = CountVectorizer().vectorize(X)

Log().debug("Vectorized text data")

X_train, X_test, y_train, y_test = train_test_split(X_encoded[:20000], y[:20000], test_size=0.2, random_state=42)

Log().debug("Split into test and training data")


clf = RuleFitClassifier(n_estimators=1000, max_rules=3000)
clf.feature_names = CountVectorizer().get_feature_names()
clf.fit(X_train, y_train)

acc = clf.score(X_test, y_test)
Log().debug(f"Accuracy: {acc:.4f}")

rules = clf._get_rules()

real_rules = rules[rules['type'] == 'rule']
real_rules = real_rules[real_rules.coef > 0].sort_values(by='support', ascending=False) # type: ignore
real_rules = real_rules.sort_values(by='coef', ascending=False)

for _, rule in real_rules.head(20).iterrows():
    Log().debug(f"Rule: {rule['rule']}, Coef: {rule['coef']:.3f}, Support: {rule['support']:.3f}")

