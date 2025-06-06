

import json
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.vectorizers.vectorizers import CountVectorizer
from spam_detector.util.debug import Log
from scipy.sparse import csr_matrix

def batch_vectorize_and_store(batch_size: int = 1000):
    connection = EmbeddingsDatabaseConnection()
    total_count = connection.get_count()

    Log().info(f"Total entries to process: {total_count}")
    
    connection.delete_existing_count_vectors()
    connection.create_count_vector_table()

    for start_id in range(1, total_count + 1, batch_size):
        end_id = min(start_id + batch_size - 1, total_count)

        Log().debug(f"Fetching ID range: {start_id} to {end_id}")
        emails, labels = connection.get_strings_labels_in_range(lower_bound=start_id, upper_bound=end_id)

        if not emails:
            Log().warning(f"No data found in range {start_id}-{end_id}")
            continue

        Log().debug(f"Vectorizing {len(emails)} emails...")
        vectors = CountVectorizer().vectorize(emails)

        for i, label in enumerate(labels):
            matrix_row : csr_matrix = vectors.getrow(i)
            connection.add_count_vector(
                matrix_row=matrix_row,
                class_label=str(label)
            )

        Log().info(f"Processed and stored batch: {start_id}–{end_id}")

    Log().info("Completed vectorizing and storing all data.")

if __name__ == "__main__":
    
    batch_vectorize_and_store(10000)