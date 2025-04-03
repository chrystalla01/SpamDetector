import os
import sqlite3
import json
from email import policy
from email.parser import BytesParser
from sentence_transformers import SentenceTransformer

# Load the pretrained Sentence Transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

def load_emails_from_folder(folder_path):
    emails = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            with open(file_path, "rb") as f:
                email = BytesParser(policy=policy.default).parse(f)
                
                # Handle multipart emails correctly
                if email.is_multipart():
                    content = "".join(
                        part.get_payload(decode=True).decode(errors="ignore")
                        for part in email.walk()
                        if part.get_content_type() == "text/plain"
                    )
                else:
                    content = email.get_payload(decode=True).decode(errors="ignore")

                emails.append(content)  # ONLY appending cleaned text content
    return emails

def clean_text(text):
    #text cleaning - lowercasing, no spaces
    return text.strip().lower()


# Connect to (or create) the SQLite database
def store_embeddings(sentences, embeddings, label):
    conn = sqlite3.connect("embeddings.sqlite")
    cursor = conn.cursor()

    # cursor.execute("DROP TABLE IF EXISTS sentence_embeddings")

    # Create a table to store sentences and embeddings
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS sentence_embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sentence TEXT,
        embedding TEXT,
        label TEXT 
    )
    ''')

    # Insert each sentence and its corresponding embedding into the database
    for sentence, embedding in zip(sentences, embeddings):
        # Convert the numpy array to a list and then to a JSON string
        embedding_json = json.dumps(embedding.tolist())
        cursor.execute("INSERT INTO sentence_embeddings (sentence, embedding, label) VALUES (?, ?, ?)",
                    (sentence, embedding_json, label))

    # Commit the changes and close the connection
    conn.commit()
    conn.close()

def process_emails(email_folder, label):
    #Load, clean, vectorize, and store emails in the database
    emails = load_emails_from_folder(email_folder)
    cleaned_emails = [clean_text(email) for email in emails]
    embeddings = model.encode(cleaned_emails)
    store_embeddings(cleaned_emails, embeddings, label)
    print(f"Processed {len(cleaned_emails)} {label} emails and stored embeddings.")

DATASET_FOLDER = "Dataset/SpamAssassin"
HAM_FOLDER = "Dataset/SpamAssasin/Ham"
SPAM_FOLDER = "Dataset/SpamAssasin/Spam"


process_emails(HAM_FOLDER, "ham")
process_emails(SPAM_FOLDER, "spam")
