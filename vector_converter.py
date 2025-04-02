import sqlite3
import json
from sentence_transformers import SentenceTransformer

# 1. Load the pretrained Sentence Transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. The sentences to encode
sentences = [
    "The weather is lovely today.",
    "It's so sunny outside!",
    "He drove to the stadium.",
]

# 3. Encode the sentences to get embeddings
embeddings = model.encode(sentences)

# 4. Connect to (or create) the SQLite database
conn = sqlite3.connect("embeddings.sqlite")
cursor = conn.cursor()

# 5. Create a table to store sentences and embeddings
cursor.execute('''
CREATE TABLE IF NOT EXISTS sentence_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sentence TEXT,
    embedding TEXT
)
''')

# 6. Insert each sentence and its corresponding embedding into the database
for sentence, embedding in zip(sentences, embeddings):
    # Convert the numpy array to a list and then to a JSON string
    embedding_list = embedding.tolist()
    embedding_json = json.dumps(embedding_list)
    cursor.execute("INSERT INTO sentence_embeddings (sentence, embedding) VALUES (?, ?)",
                   (sentence, embedding_json))

# 7. Commit the changes and close the connection
conn.commit()
conn.close()
