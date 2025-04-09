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
        
        self.add_embedding_ps = "INSERT INTO email_embeddings (sentence, embedding, label) VALUES (?, ?, ?)"
        self.drop_table_ps = "DROP TABLE IF EXISTS email_embeddings"
        self.count_datapoints_ps = "SELECT COUNT(*) FROM email_embeddings"
        self.get_first_row_ps = "SELECT * FROM email_embeddings WHERE email_embeddings.id=1"
        self.get_all_vectors_labels_ps = "SELECT embedding, label FROM email_embeddings ORDER BY id ASC"
        
    
    def add_embedding(self, original_text : str, vector_string : str, class_label : str) -> None:
        self.cursor.execute(self.add_embedding_ps, (original_text, vector_string, class_label))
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
        
    def delete_existing_embeddings(self):
        self.cursor.execute(self.drop_table_ps)
        self.connection.commit()
        Log().debug("Deleted existing embeddings from embedding database")
        
    def get_datapoint_count(self) -> int:
        self.cursor.execute(self.count_datapoints_ps)
        return self.cursor.fetchone()[0]
    
    def get_vector_size(self) -> int:
        self.cursor.execute(self.get_first_row_ps)
        vector_list : List[int] = json.loads(self.cursor.fetchone()[2])
        return len(vector_list)
    
    def get_all_vectors_labels(self) -> Tuple[ntp.NDArray[np.float64], ntp.NDArray[np.int_]]:
        self.cursor.execute(self.get_all_vectors_labels_ps)
        result  = self.cursor.fetchall()
        
        # Separate the vectors and labels columns
        column1:List[float] = [json.loads(row[0]) for row in result]
        column2: List[int] = [int(row[1]) for row in result]

        return np.array(column1), np.array(column2)

    # This might be required for rule-based classifiers as they need bare text, not embeddings
    def get_all_text_labels(self) -> Tuple[ntp.NDArray[np.str_], ntp.NDArray[np.str_]]:
        return np.array(""), np.array("")
        
        
        

