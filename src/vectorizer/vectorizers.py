
from abc import abstractmethod
import re
from typing import Any, Iterable, List, Self
import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import CountVectorizer as CountVectorizerSK
import string

from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.common.abstract_singleton import AbstractSingleton
from src.util.debug import Log


class AbstractVectorizer(AbstractSingleton):

    @abstractmethod
    def vectorize(self, text) -> np.ndarray:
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
    
class AbstractFittableVectorizer(AbstractVectorizer):

    @abstractmethod
    def fit(self, X) -> Self:
        pass

class InterpretableVectorizerMixin():
    
    @abstractmethod
    def get_feature_names(self) -> np.ndarray[Any, Any]:
        pass

class SBertEmbedder(AbstractVectorizer):
    
    def _init_hook(self) -> None:
        from sentence_transformers import SentenceTransformer # avoid initializing library if not necessary
        # Load the pretrained Sentence Transformer model
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        
    def vectorize(self, text) -> np.ndarray:
        return self.model.encode(sentences=clean_text(text), convert_to_numpy=True, normalize_embeddings=True, device="cpu", precision="float32", prompt=None)
    
    def get_embedding_length(self) -> int:
        return 384
    
class CountVectorizer(AbstractFittableVectorizer, InterpretableVectorizerMixin):
    
    def _init_hook(self, *args: Any, **kwargs: Any) -> None:
        return super()._init_hook(*args, **kwargs)
    
    def vectorize(self, text) -> np.ndarray:
        if getattr(self, "model_", None) is not None:                
            return self.model_.transform(text) # type: ignore
        else:
            raise NotFittedError("Count vectorizer has not been fitted, call fit() before trying to vectorize text")
    
    def get_embedding_length(self) -> int:
        return super().get_embedding_length()
    
    def fit(self, X : List[Any] | np.ndarray) -> Self:
        if getattr(self, "model_", None) is None:
            self.model_ = CountVectorizerSK(binary=True, max_features=10000, stop_words='english')
        if isinstance(X, (list, np.ndarray)):
            total_items = EmbeddingsDatabaseConnection().get_count()
            input_len = len(X)
            if input_len != total_items:
                Log().warning(f"You're not using all available text data to fit [{self.__class__.__name__}], classifiers might not be able to extract each feature name interpretably. Currently using: {input_len}/{total_items} total.")
        self.model_.fit(X)
        return self
    
    def get_feature_names(self) -> np.ndarray[Any, Any]:
        """Extracts the names for learned features

        Returns:
            np.ndarray[Any, Any]: List of codes and which names (words in dataset) they correspond to
        """
        return self.model_.get_feature_names_out()
    
    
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











