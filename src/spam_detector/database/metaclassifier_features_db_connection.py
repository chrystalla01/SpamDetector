import json
import os
import sqlite3
from typing import List, Tuple
from spam_detector.common.abstract_singleton import AbstractSingleton
from spam_detector.util.debug import Log
import numpy as np

class MetaclassifierFeaturesDatabaseConnection(AbstractSingleton):

    def _init_hook(self) -> None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(current_dir, '..', '..', '..', 'data', 'dataset')
        data_dir = os.path.normpath(data_dir)

        db_path = os.path.join(data_dir, 'metaclassifier.sqlite3')

        self.connection = sqlite3.connect(db_path)
        self.cursor = self.connection.cursor()
        
    def create_feature_table(self) -> None:
        self.cursor.execute('''CREATE TABLE IF NOT EXISTS meta_features (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            meta_vector TEXT,
            label INTEGER
        )''')
        self.connection.commit()
        Log().debug("Setup meta feature table", self)
        
    def add_feature_vectors(self, feature_array : List[np.ndarray], label_array) -> None:
        string_feature_array = [json.dumps(feature.tolist()) for feature in feature_array]
        self.cursor.executemany('''INSERT INTO meta_features (meta_vector, label) VALUES (?, ?)''', (zip(string_feature_array, label_array.tolist())))
        self.connection.commit()
        
    def delete_feature_table(self) -> None:
        self.cursor.execute('''DROP TABLE IF EXISTS meta_features''')
        self.connection.commit()
        Log().debug("Deleted feature table")
        
    def get_all_feature_vectors_labels(self) -> Tuple[List[float], List[int]]:
        self.cursor.execute('''SELECT meta_vector, label FROM meta_features''')
        result  = self.cursor.fetchall()
        
        # Separate the vectors and labels columns
        vectors:List[float] = [json.loads(row[0]) for row in result]
        labels: List[int] = [int(row[1]) for row in result]

        return vectors, labels
        
        
        
    
        
    