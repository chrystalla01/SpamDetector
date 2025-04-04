
from email import policy
from email.parser import BytesParser
import json
import os
import numpy as np
from util.debug import Log, Timer
from vectorizer.vectorizers import SBertEmbedder
from database.embeddings_db_connection import EmbeddingsDatabaseConnection

def load_emails_from_folder(folder_path):
    emails = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            with open(file_path, "rb") as f:
                email = BytesParser(policy=policy.default).parse(f) # type: ignore
                
                # Handle multipart emails correctly
                if email.is_multipart():
                    content = "".join(
                        part.get_payload(decode=True).decode(errors="ignore") # type: ignore
                        for part in email.walk()
                        if part.get_content_type() == "text/plain"
                    )
                else:
                    content = email.get_payload(decode=True).decode(errors="ignore") # type: ignore

                emails.append(content)  # ONLY appending cleaned text content
    return emails

# Connect to (or create) the SQLite database
def store_embeddings(sentences, embeddings, label):
    embeddings_database = EmbeddingsDatabaseConnection()
    # Insert each sentence and its corresponding embedding into the database
    for sentence, embedding in zip(sentences, embeddings):
        # Convert the numpy array to a list and then to a JSON string
        embedding_json = json.dumps(embedding.tolist())
        embeddings_database.add_embedding(sentence, embedding_json, label)
        

def embed_emails(sentences) -> np.ndarray:
    vectorizer = SBertEmbedder()
    result_array = np.empty((len(sentences), vectorizer.get_embedding_length()))
    timer = Timer()
    timer.start("SBERT Embedding")
    for i, sentence in enumerate(sentences):
        result_array[i] = vectorizer.vectorize(sentence)
    timer.stop()
    return result_array

def process_emails(email_folder, label):
    #Load, clean, vectorize, and store emails in the database
    emails = load_emails_from_folder(email_folder)
    #cleaned_emails = [clean_text(email) for email in emails]
    embeddings = embed_emails(emails)
    store_embeddings(emails, embeddings, label)
    Log().info(f"Processed {len(emails)} {label} emails and stored embeddings.")

DATASET_FOLDER = "../../data/dataset/SpamAssassin"
HAM_FOLDER = DATASET_FOLDER + "/Ham"
SPAM_FOLDER = DATASET_FOLDER + "/Spam"

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, '..', '..', 'data', 'dataset', 'SpamAssasin')
    data_dir = os.path.normpath(data_dir)
    
    embeddings_database = EmbeddingsDatabaseConnection()
    embeddings_database.delete_existing_embeddings()
    embeddings_database.create_table()
    
    process_emails(data_dir + "/Ham", "ham")
    process_emails(data_dir + "/Spam", "spam")