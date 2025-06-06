from email import policy
from email.parser import BytesParser
import json
import os
import csv
import sys
import numpy as np
from spam_detector.util.debug import Log, Timer
from spam_detector.vectorizers.vectorizers import SBertEmbedder
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
csv.field_size_limit(10**7)  # 10 million characters

def load_emails_from_folder(folder_path, label_str):
    emails = []
    labels = []
    label = 1 if label_str == "spam" else 0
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
                    #only add non empty emials 
                if content.strip():
                    emails.append(content)  # ONLY appending cleaned text content
                    labels.append(label)
    return emails, labels

def load_csv_emails(csv_path):
    emails = []
    labels = []
    if csv_path and os.path.exists(csv_path): 
        with open(csv_path, newline='', encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            next(reader)  # skip header row
            for row in reader:
                if len(row) >= 2:  # ensure there are both label and text columns
                    label = int(row[0].strip())  # convert label to 0 or 1
                    email_text = row[1].strip()  # Extract email content
                    if email_text:  # Ensure it's not empty
                        labels.append(label)
                        emails.append(email_text)

    return labels, emails  # Return both labels and email texts


# Connect to (or create) the SQLite database
def store_embeddings(sentences, embeddings, labels):
    embeddings_database = EmbeddingsDatabaseConnection()
    # Insert each sentence and its corresponding embedding into the database
    for sentence, embedding, label in zip(sentences, embeddings, labels):
        # Convert the numpy array to a list and then to a JSON string
        embedding_json = json.dumps(embedding.tolist())
        embeddings_database.add_embedding(sentence, embedding_json, str(label))


#the prompt parameter is optional and can be used
#to provide additional context or instructions for the embedding process
# for example prompt=" classification"
def embed_emails(sentences, prompt=None) -> np.ndarray:
    if not sentences:
        return np.array([]) #retyrn empty array if no emails to embed
    vectorizer = SBertEmbedder()
    result_array = np.empty((len(sentences), vectorizer.get_embedding_length()))
    timer = Timer()
    timer.start("SBERT Embedding")
    for i, sentence in enumerate(sentences):
        if prompt:
            result_array[i] = vectorizer.vectorize(sentence)  # Pass the prompt
        else:
            result_array[i] = vectorizer.vectorize(sentence)  # Default behavior

    timer.stop()
    return result_array


def process_emails(email_folder=None, csv_file=None, label=None):
    # Loads, vectorizes, and stores emails in the database.
    emails = []
    labels = []

    # Load emails from .txt folder
    if email_folder:
        email_texts, email_labels = load_emails_from_folder(email_folder, label)
        emails.extend(email_texts)
        labels.extend(email_labels)

    # Load emails from CSV
    if csv_file:
        csv_labels, csv_emails = load_csv_emails(csv_file)
        emails.extend(csv_emails)
        labels.extend(csv_labels)

    if emails:
        embeddings = embed_emails(emails)
        store_embeddings(emails, embeddings, labels)
        Log().info(f"Processed {len(emails)} {label if email_folder else 'CSV'} emails and stored embeddings.")


# Fixed paths to match the actual directory structure
HAM_FOLDER = "team15/data/dataset/SpamAssasin/Ham"
SPAM_FOLDER = "team15/data/dataset/SpamAssasin/Spam"
ENRON_CSV = "team15/data/dataset/Enron_TREC/combined_data.csv"

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    embeddings_database = EmbeddingsDatabaseConnection()
    embeddings_database.delete_existing_embeddings()
    embeddings_database.create_table()
    
    # Process SpamAssassin Dataset 
    process_emails(email_folder=HAM_FOLDER, label="ham")
    process_emails(email_folder=SPAM_FOLDER, label="spam")

    # Process Enron Dataset 
    process_emails(csv_file=ENRON_CSV)
    
    # Print summary of processed data
    total_count = embeddings_database.get_count()
    spam_count = embeddings_database.get_count_by_label("1")
    ham_count = embeddings_database.get_count_by_label("0")
    
    print(f"Data processing complete!")
    print(f"Total emails processed: {total_count}")
    print(f"Spam emails: {spam_count}")
    print(f"Ham emails: {ham_count}")