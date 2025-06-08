
from typing import Any
import pytest

@pytest.fixture
def dummy_dataset() -> tuple[Any, Any]:
    X: list[list[float]] = []
    y: list[int] = []
    
    return X, y