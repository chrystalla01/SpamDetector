import os
import sys
from typing import List, Tuple
import numpy as np

from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.vectorizer.vectorizers import clean_text
from src.util.debug import Log, Timer

def process_and_store_cleaned_data():
    """
    Read email data from the embeddings database, clean the text,
    and store both original and cleaned versions in a new table.
    This version processes data directly from the database in chunks
    to avoid memory issues.
    """
    # Get database connection
    db = EmbeddingsDatabaseConnection()
    
    # Create the cleaned data table
    db.delete_existing_cleaned_data()
    db.create_cleaned_data_table()
    
    # Get total count of emails
    total_count = db.get_count()
    print(f"Total emails to process: {total_count}")
    
    # Process data in batches to avoid memory issues
    batch_size = 100
    
    timer = Timer()
    timer.start("Cleaning and storing text data")
    
    processed_count = 0
    offset = 0
    
    while offset < total_count:
        # Get a batch of emails
        db.cursor.execute(
            "SELECT id, sentence, label FROM email_embeddings ORDER BY id LIMIT ? OFFSET ?", 
            (batch_size, offset)
        )
        batch = db.cursor.fetchall()
        
        if not batch:
            break
            
        # Clean each text in the batch
        for email_id, text, label in batch:
            try:
                cleaned = clean_text(text)
                
                # Store the cleaned text in the database (truncate original text to save space)
                db.add_cleaned_text(
                    original_text=text[:500] if text else "",  # Store truncated original to save space
                    cleaned_text=cleaned,
                    class_label=label,
                    embedding_id=email_id
                )
                
                processed_count += 1
                if processed_count % 100 == 0:
                    print(f"Processed {processed_count}/{total_count} emails")
            except Exception as e:
                print(f"Error processing email ID {email_id}: {str(e)}")
        
        # Move to next batch
        offset += batch_size
    
    timer.stop()
    
    # Print summary
    final_count = db.cursor.execute("SELECT COUNT(*) FROM cleaned_emails").fetchone()[0]
    print(f"Data cleaning complete!")
    print(f"Total emails processed and stored: {final_count}")
    
    # Print a sample of cleaned data
    db.cursor.execute("SELECT original_text, cleaned_text, label FROM cleaned_emails LIMIT 3")
    samples = db.cursor.fetchall()
    print("\nSample of cleaned data:")
    for orig, cleaned, label in samples:
        print(f"Label: {label}")
        print(f"Original (excerpt): {orig[:100]}...")
        print(f"Cleaned: {cleaned[:100]}...")
        print("-" * 80)

if __name__ == "__main__":
    print("Starting data cleaning process...")
    process_and_store_cleaned_data() 