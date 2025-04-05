
from abc import abstractmethod
import re
import numpy as np
from sentence_transformers import SentenceTransformer
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from src.common.abstract_singleton import AbstractSingleton


class AbstractVectorizer(AbstractSingleton):

    @abstractmethod
    def vectorize(self, text : str) -> np.ndarray:
        """Call the vectorizer

        Args:
            text (str): text to convert to vector form

        Returns:
            np.ndarray: text converted to vector form, returned as a numpy array
        """
        pass
    
    @abstractmethod
    def get_embedding_length(self) -> int:
        """Get the expected embedding length of the concrete vectorizer

        Returns:
            int: expected vector length
        """

class SBertEmbedder(AbstractVectorizer):
    
    def _init_hook(self) -> None:
        # Load the pretrained Sentence Transformer model
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        
    def vectorize(self, text : str) -> np.ndarray:
        return self.model.encode(sentences=clean_text(text), convert_to_numpy=True, normalize_embeddings=True, precision="float32", prompt=None)
    
    def get_embedding_length(self) -> int:
        return 384
    
def clean_text(text: str) -> str:
    # Lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove punctuation (but keep numbers)
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    return text











