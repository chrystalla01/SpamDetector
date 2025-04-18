from typing import Any
import numpy as np

from src.vectorizer.vectorizers import SBertEmbedder
from src.util.debug import Log

def test_SBERT(text : str) -> np.ndarray:
    return SBertEmbedder().vectorize(text)

if __name__ == "__main__":
    Log().debug(f"SBERT embedding : {test_SBERT('Some test text')}")