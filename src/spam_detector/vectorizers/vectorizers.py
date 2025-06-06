
from abc import abstractmethod
import importlib
import os
import re
from typing import Any, Iterable, List, Self
from scipy.sparse import csr_matrix
import cloudpickle
import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import CountVectorizer as CountVectorizerSK
import string

from spam_detector.common.abstract_singleton import AbstractSingleton
from spam_detector.util.debug import Log
from spam_detector.util.paths import PathUtil

class AbstractVectorizer(AbstractSingleton):

    @abstractmethod
    def vectorize(self, text) -> np.ndarray | csr_matrix:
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
        
    def pickle_vectorizer(self) -> None:
        file_path = PathUtil().get_pickle_file_path(self.__class__.__name__)
        with open(file_path, 'wb') as f:
            cloudpickle.dump(self, f)
        Log().info(f"Pickled vectorizer : [{self.__class__.__name__}]", self)

    def unpickle_vectorizer(self) -> None:
        file_path = PathUtil().get_pickle_file_path(self.__class__.__name__)
        if os.path.exists(file_path):
            with open(file_path, 'rb') as f:
                self = cloudpickle.load(f)
            Log().info(f"Loaded vectorizer from pickle : [{self.__class__.__name__}]")
            return self
        else:
            Log().warning(f"Pickle file does not exist: {file_path}; Vectorizer will have to be (re)trained to be used")
            return None  # or raise an exception, or handle it as needed
    
class AbstractFittableVectorizer(AbstractVectorizer):

    @abstractmethod
    def fit(self, X) -> Self:
        pass

class InterpretableVectorizerMixin():
    
    @abstractmethod
    def get_feature_names(self) -> np.ndarray[Any, Any]:
        pass
    
    @abstractmethod
    def get_feature_count(self) -> int:
        pass

class SBertEmbedder(AbstractVectorizer):
    
    def _init_hook(self) -> None:
        from sentence_transformers import SentenceTransformer # avoid initializing library if not necessary
        # Load the pretrained Sentence Transformer model
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        
    def vectorize(self, text) -> np.ndarray:
        cleaned_text = [clean_text(email) for email in text]
        encodings = self.model.encode(sentences=cleaned_text, convert_to_numpy=True, normalize_embeddings=True, device="cpu", precision="float32", prompt=None)
        Log().debug("Encoded SBERT Vectors")
        return encodings
    
    def get_embedding_length(self) -> int:
        return 384
    
class CountVectorizer(AbstractFittableVectorizer, InterpretableVectorizerMixin):
    
    def _init_hook(self, *args: Any, **kwargs: Any) -> None:
        self.unpickle_vectorizer()
        return super()._init_hook(*args, **kwargs)
    
    def vectorize(self, text) -> csr_matrix:
        if getattr(self, "model_", None) is not None:        
            encodings = self.model_.transform(text)
            Log().debug("Encoded Word-Count Vectors")
            return encodings # type: ignore
        else:
            raise NotFittedError("Count vectorizer has not been fitted, call fit() before trying to vectorize text")
    
    def get_embedding_length(self) -> int:
        return super().get_embedding_length()
    
    def fit(self, X : List[Any] | np.ndarray) -> Self:
        from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
        if getattr(self, "model_", None) is None:
            self.model_ = CountVectorizerSK(
                ngram_range=(1, 2),
                binary=True, 
                max_features=15000, 
                stop_words='english'
            )
        else: 
            Log().warning(f"Refitting [{self.__class__.__name__}] is disabled. Remove this check to retrain another model.")
            return self
        if isinstance(X, (list, np.ndarray)):
            total_items = EmbeddingsDatabaseConnection().get_count()
            input_len = len(X)
            if input_len != total_items:
                Log().warning(f"You're not using all available text data to fit [{self.__class__.__name__}], classifiers might not be able to extract each feature name interpretably. Currently using: {input_len}/{total_items} total.")
        self.model_.fit(X)
        self.pickle_vectorizer()
        return self
    
    def get_feature_names(self) -> np.ndarray[Any, Any]:
        """Extracts the names for learned features

        Returns:
            np.ndarray[Any, Any]: List of codes and which names (words in dataset) they correspond to
        """
        return self.model_.get_feature_names_out()
    
    def get_feature_count(self) -> int:
        return self.model_.get_feature_names_out().__len__()
    
    
class TfidfNgramVectorizer(AbstractFittableVectorizer, InterpretableVectorizerMixin):
    
    def _init_hook(self, *args: Any, **kwargs: Any) -> None:
        self.unpickle_vectorizer()
        return super()._init_hook(*args, **kwargs)
    
    def vectorize(self, text) -> csr_matrix:
        if getattr(self, "model_", None) is not None:
            return self.model_.transform(text)  # type: ignore
        else:
            raise NotFittedError("TF-IDF vectorizer has not been fitted. Call fit() before vectorizing text.")
    
    def get_embedding_length(self) -> int:
        return super().get_embedding_length()

    def fit(self, X: List[Any] | np.ndarray) -> Self:
        from sklearn.feature_extraction.text import TfidfVectorizer as TfidfVectorizerSK
        if getattr(self, "model_", None) is None:
            self.model_ = TfidfVectorizerSK(
                ngram_range=(1, 2),     # unigrams + bigrams
                max_features=15000,
                stop_words='english',
                binary=True,
                use_idf=True,
                smooth_idf=True,
                sublinear_tf=True
            )
        else: 
            Log().warning(f"Refitting [{self.__class__.__name__}] is disabled. Remove this check to retrain another model.")
            return self
        if isinstance(X, (list, np.ndarray)):
            total_items = EmbeddingsDatabaseConnection().get_count()
            input_len = len(X)
            if input_len != total_items:
                Log().warning(
                    f"You're not using all available text data to fit [{self.__class__.__name__}]. "
                    f"Currently using: {input_len}/{total_items} total."
                )
        self.model_.fit(X)
        self.pickle_vectorizer()
        return self

    def get_feature_names(self) -> np.ndarray[Any, Any]:
        return self.model_.get_feature_names_out()
    
    def get_feature_count(self) -> int:
        return 15000 # TODO fix this
    
    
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











