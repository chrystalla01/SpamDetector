import os
from common.abstract_singleton import AbstractSingleton
import sqlite3
import numpy as np

class EmbeddingsDatabaseConnection(AbstractSingleton):

    def init_hook(self) -> None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(current_dir, '..', '..', 'data', 'dataset')
        data_dir = os.path.normpath(data_dir)
        self.connection = sqlite3.connect(data_dir + "/embeddings.sqlite3")
        self.cursor = self.connection.cursor()
        
        self.add_embedding_ps = "INSERT INTO email_embeddings (sentence, embedding, label) VALUES (?, ?, ?)"
        self.drop_table_ps = "DROP TABLE IF EXISTS email_embeddings"
        
    
    def add_embedding(self, original_text : str, vector_string : str, class_label : str) -> None:
        self.cursor.execute(self.add_embedding_ps, (original_text, vector_string, class_label))
        self.connection.commit()
        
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
        
    def delete_existing_embeddings(self):
        self.cursor.execute(self.drop_table_ps)
        self.connection.commit()
        
        

