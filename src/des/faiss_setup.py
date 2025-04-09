import faiss
import numpy as np
from src.classifier.classifier_manager import ClassifierManager
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection


manager = ClassifierManager()
classifier_dict = manager.get_all_classifiers()
classifiers = list(classifier_dict.values())

tuples: list[tuple[int, int]] = []
for classifier in classifiers:
    tuples.extend(classifier.get_prediction_tuples())

prediction_array = np.array(tuples)

emb_db_conn = EmbeddingsDatabaseConnection()
encoded_data_and_labels = emb_db_conn.get_all_vectors_labels()
encoded_data = encoded_data_and_labels[0]

vector_dimension = encoded_data.shape[1]
index = faiss.IndexFlatL2(vector_dimension)
faiss.normalize_L2(encoded_data)
index.add(encoded_data)

print(prediction_array.shape)

data_ids = [x[0] for x in tuples]
predictions = [y[0] for y in tuples]

print(data_ids[0])
print(predictions[0])