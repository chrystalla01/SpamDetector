import os
import sys
import numpy as np
from typing import Tuple, List, Dict, Any

from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.util.debug import Log

class DataRetriever:
    """
    Helper class to retrieve processed data from the database
    for use in classification tasks.
    """
    
    def __init__(self):
        self.db = EmbeddingsDatabaseConnection()
    
    def get_cleaned_data(self, limit: int = None, offset: int = 0, label: str = None, source: str = None) -> List[Tuple[str, str, str]]:
        """
        Get cleaned email text and labels
        
        Args:
            limit: Maximum number of records to retrieve (None for all)
            offset: Starting offset
            label: Filter by specific label ("0" for ham, "1" for spam, None for both)
            source: Filter by source dataset ("SpamAssassin", "Enron", None for both)
            
        Returns:
            List of tuples (cleaned_text, label, source)
        """
        self.db.cursor.execute("PRAGMA table_info(cleaned_emails)")
        columns = [column[1] for column in self.db.cursor.fetchall()]
        has_source = 'source' in columns
        
        query = f"SELECT cleaned_text, label{', source' if has_source else ''} FROM cleaned_emails"
        params = []
        conditions = []
        
        if label is not None:
            conditions.append("label = ?")
            params.append(label)
            
        if source is not None and has_source:
            conditions.append("source LIKE ?")
            params.append(f"%{source}%")
            
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
            
        query += " ORDER BY id"
        
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        
        self.db.cursor.execute(query, params)
        return self.db.cursor.fetchall()
    
    def get_embeddings_with_labels(self, limit: int = None, offset: int = 0, label: str = None, source: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get email embeddings with their labels.
        This provides vectorized data ready for machine learning models.
        
        Args:
            limit: Maximum number of records to retrieve (None for all)
            offset: Starting offset
            label: Filter by specific label ("0" for ham, "1" for spam, None for both)
            source: Filter by source dataset ("SpamAssassin", "Enron", None for both)
            
        Returns:
            Tuple of (embeddings_array, labels_array)
        """
        self.db.cursor.execute("PRAGMA table_info(cleaned_emails)")
        columns = [column[1] for column in self.db.cursor.fetchall()]
        has_source = 'source' in columns
        filter_by_source = source is not None and has_source
        
        if filter_by_source:
            query = """
            SELECT e.embedding, e.label 
            FROM email_embeddings e
            JOIN cleaned_emails c ON e.id = c.email_embedding_id
            """
            table_prefix = "e"
        else:
            query = "SELECT embedding, label FROM email_embeddings"
            table_prefix = ""
        
        params = []
        conditions = []
        
        if label is not None:
            if table_prefix:
                conditions.append(f"{table_prefix}.label = ?")
            else:
                conditions.append("label = ?")
            params.append(label)
            
        if filter_by_source:
            conditions.append("c.source LIKE ?")
            params.append(f"%{source}%")
            
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        
        if table_prefix:
            query += f" ORDER BY {table_prefix}.id"
        else:
            query += " ORDER BY id"
        
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        
        self.db.cursor.execute(query, params)
        results = self.db.cursor.fetchall()
        
        import json
        embeddings = [np.array(json.loads(row[0])) for row in results]
        labels = [int(row[1]) for row in results]
        
        return np.array(embeddings), np.array(labels)
    
    def get_data_stats(self) -> Dict[str, Any]:
        """Get statistics about the available data"""
        
        stats = {
            "total_emails": self.db.get_count(),
            "spam_count": self.db.get_count_by_label("1"),
            "ham_count": self.db.get_count_by_label("0"),
            "embedding_dimension": self.db.get_vector_size() if self.db.get_count() > 0 else 0,
            "cleaned_data_count": self.db.cursor.execute("SELECT COUNT(*) FROM cleaned_emails").fetchone()[0]
        }
        
        self.db.cursor.execute("PRAGMA table_info(cleaned_emails)")
        columns = [column[1] for column in self.db.cursor.fetchall()]
        
        if 'source' in columns:
            self.db.cursor.execute("SELECT source, COUNT(*) FROM cleaned_emails GROUP BY source")
            source_stats = {row[0]: row[1] for row in self.db.cursor.fetchall()}
            stats["source_distribution"] = source_stats
        
        return stats

if __name__ == "__main__":
    retriever = DataRetriever()
    
    stats = retriever.get_data_stats()
    print("=== Data Statistics ===")
    print(f"Total emails: {stats['total_emails']}")
    print(f"Spam emails: {stats['spam_count']}")
    print(f"Ham emails: {stats['ham_count']}")
    print(f"Embedding dimension: {stats['embedding_dimension']}")
    print(f"Cleaned data count: {stats['cleaned_data_count']}")
    
    if "source_distribution" in stats:
        print("\n=== Source Distribution ===")
        for source, count in stats["source_distribution"].items():
            print(f"{source}: {count} emails")
    
    print("\n=== Sample of Cleaned Data ===")
    cleaned_sample = retriever.get_cleaned_data(limit=3)
    for row in cleaned_sample:
        text, label = row[0], row[1]
        source = row[2] if len(row) > 2 else "Unknown"
        print(f"Label: {label}, Source: {source}")
        print(f"Text: {text[:100]}...")
        print("-" * 60)
    
    try:
        print("\n=== Sample of Embeddings ===")
        X, y = retriever.get_embeddings_with_labels(limit=3)
        for i, (embedding, label) in enumerate(zip(X, y)):
            print(f"Email {i+1} - Label: {label}")
            print(f"Embedding shape: {embedding.shape}")
            print(f"First 5 values: {embedding[:5]}")
            print("-" * 60)
            
        if "source_distribution" in stats:
            for source in stats["source_distribution"]:
                source_name = source.split()[0]
                print(f"\n=== Sample from {source_name} ===")
                try:
                    source_sample = retriever.get_cleaned_data(limit=2, source=source_name)
                    for row in source_sample:
                        text, label = row[0], row[1]
                        source_val = row[2] if len(row) > 2 else "Unknown"
                        print(f"Label: {label}, Source: {source_val}")
                        print(f"Text: {text[:100]}...")
                        print("-" * 60)
                except Exception as e:
                    print(f"Error getting samples from {source_name}: {str(e)}")
    except Exception as e:
        print(f"Error: {str(e)}")