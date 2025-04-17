import json
import os
from typing import List, Tuple

import gdown

from src.common.abstract_singleton import AbstractSingleton
import sqlite3
import numpy as np
import numpy.typing as ntp

from src.util.debug import Log

class EmbeddingsDatabaseConnection(AbstractSingleton):

    def _init_hook(self) -> None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(current_dir, '..', '..', 'data', 'dataset')
        data_dir = os.path.normpath(data_dir)

        # Download it
        db_path = os.path.join(data_dir, 'embeddings.sqlite3')
        file_id = '1dGZu15dWT6msT7t67NGsYw3B5YNtXHw7'

        if not os.path.exists(db_path) or os.path.getsize(db_path) < 500 * 1024 * 1024:
            Log().info("Downloading embeddings DB from Google Drive...", self)
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, db_path, quiet=False)

        self.connection = sqlite3.connect(db_path)
        self.cursor = self.connection.cursor()
        
    
    def add_embedding(self, original_text : str, vector_string : str, class_label : str) -> None:
        self.cursor.execute("INSERT INTO email_embeddings (sentence, embedding, label) VALUES (?, ?, ?)", (original_text, vector_string, class_label))
        self.connection.commit()
        #Log().debug(f"Added embedding to db: {original_text[:20]}... : {vector_string} : {class_label}")
        
    def create_table(self) -> None:
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS email_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sentence TEXT,
            embedding TEXT,
            label TEXT 
        )
        ''')
        self.connection.commit()
        Log().debug("Created embeddings table")
        
    def create_cleaned_data_table(self) -> None:
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS cleaned_emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_text TEXT,
            cleaned_text TEXT,
            label TEXT,
            email_embedding_id INTEGER,
            FOREIGN KEY (email_embedding_id) REFERENCES email_embeddings (id)
        )
        ''')
        self.connection.commit()
        Log().debug("Created cleaned emails table")
        
    def add_cleaned_text(self, original_text: str, cleaned_text: str, class_label: str, embedding_id: int = None) -> None:
        self.cursor.execute("INSERT INTO cleaned_emails (original_text, cleaned_text, label, email_embedding_id) VALUES (?, ?, ?, ?)", 
                          (original_text, cleaned_text, class_label, embedding_id))
        self.connection.commit()
        
    def get_cleaned_data(self) -> List[Tuple[str, str]]:
        self.cursor.execute("SELECT cleaned_text, label FROM cleaned_emails ORDER BY id ASC")
        return self.cursor.fetchall()
        
    def delete_existing_cleaned_data(self) -> None:
        self.cursor.execute("DROP TABLE IF EXISTS cleaned_emails")
        self.connection.commit()
        Log().debug("Deleted existing cleaned emails table")
        
    def get_count(self) -> int:
        """Get total count of emails in the database"""
        self.cursor.execute("SELECT COUNT(*) FROM email_embeddings")
        return self.cursor.fetchone()[0]
    
    def get_count_by_label(self, label: str) -> int:
        """Get count of emails with specific label"""
        self.cursor.execute("SELECT COUNT(*) FROM email_embeddings WHERE label = ?", (label,))
        return self.cursor.fetchone()[0]
        
    def delete_existing_embeddings(self):
        self.cursor.execute("DROP TABLE IF EXISTS email_embeddings")
        self.connection.commit()
        Log().debug("Deleted existing embeddings from embedding database")
        
    def get_datapoint_count(self) -> int:
        self.cursor.execute("SELECT COUNT(*) FROM email_embeddings")
        return self.cursor.fetchone()[0]
    
    def get_vector_size(self) -> int:
        self.cursor.execute("SELECT * FROM email_embeddings WHERE email_embeddings.id=1")
        vector_list : List[int] = json.loads(self.cursor.fetchone()[2])
        return len(vector_list)
    
    def get_all_vectors_labels(self) -> Tuple[ntp.NDArray[np.float64], ntp.NDArray[np.int_]]:
        self.cursor.execute("SELECT embedding, label FROM email_embeddings ORDER BY id ASC")
        result  = self.cursor.fetchall()
        
        # Separate the vectors and labels columns
        column1:List[float] = [json.loads(row[0]) for row in result]
        column2: List[int] = [int(row[1]) for row in result]
        
        #Log().debug(f"Data preview : {column1[:3]}; {column2[:3]}")

        return np.array(column1), np.array(column2)
    
    def get_all_strings_labels(self) -> Tuple[ntp.NDArray[np.str_], ntp.NDArray[np.int_]]:
        self.cursor.execute("SELECT sentence, label FROM email_embeddings ORDER BY id ASC")
        result = self.cursor.fetchall()
        
        # Separate the sentence and labels columns
        column1:List[str] = [str(row[0]) for row in result]
        column2: List[int] = [int(row[1]) for row in result]
        
        return np.array(column1), np.array(column2)
        
        
        

