
import os
import sqlite3
from typing import Any, List, Tuple


class ClassifierPerformanceDatabaseConnection():
    """A connection object providing easy access to operations on a classifier-specific performance database
    """
    
    def __init__(self, database_dir : str, database_name : str) -> None:
        path = os.path.join(database_dir, database_name + ".sqlite3")
        self.connection = sqlite3.connect(database_dir + "/" + database_name + ".sqlite3")
        self.cursor = self.connection.cursor()
        
        self.create_table() # Make sure table exists
        
        
    def create_table(self) -> None:
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS trained_classifier_performance (
            datapoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
            predicted_label TEXT,
            actual_label TEXT,
            predicted_correctly BOOLEAN
        )''')
        self.connection.commit()

    def add_prediction_info(self, predicted_labels, actual_labels, predicted_correctly) -> None:
        self.cursor.executemany('''
            INSERT INTO trained_classifier_performance (predicted_label, actual_label, predicted_correctly)
            VALUES (?, ?, ?)
        ''', zip(predicted_labels, actual_labels, predicted_correctly))
        self.connection.commit()
    
    def clear_previous_prediction_info(self) -> None:
        self.cursor.execute('''
        DROP TABLE IF EXISTS trained_classifier_performance
        ''')
        self.connection.commit()
        self.create_table() # Recreate table

    def get_datapointID_and_prediction(self) -> Tuple[list[int], list[int]]:
        self.cursor.execute("SELECT datapoint_id, predicted_correctly FROM trained_classifier_performance")
        result = self.cursor.fetchall()
        
        idref = [int(row[0]) for row in result]
        pred = [int(row[1]) for row in result]
        
        return idref, pred
        
        