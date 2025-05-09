from sklearn.svm import OneClassSVM
from sklearn.model_selection import ParameterGrid
from typing import Any, Dict, Tuple
from numpy.typing import NDArray
import numpy as np

from src.classifier.base import AbstractClassifier


class OneClassSVMClassifier(AbstractClassifier[Any]):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the classifier and call the init hook."""
        super().__init__(*args, **kwargs)
        self._init_hook(*args, **kwargs)

    def _init_hook(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the One-Class SVM model with default parameters."""
        self.model = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)
        self.hyperparameter_space = [
            {"name": "nu", "type": "continuous", "domain": (0.01, 0.5)},  # Sensitivity parameter.
            {"name": "gamma", "type": "categorical", "domain": ["scale", "auto"]},  # Kernel coefficient.
            {"name": "kernel", "type": "categorical", "domain": ["linear", "rbf", "poly", "sigmoid"]},  # Kernel type.
        ]

    def _fit_init(self) -> None:
        """Hook for initialization during the fit process."""
        pass

    def _fit_train(self, X: NDArray[Any], y: NDArray[Any]) -> "OneClassSVMClassifier":
        """Train the One-Class SVM model on the input data."""
        self.model.fit(X)
        return self

    def _predict(self, X: NDArray[Any]) -> NDArray[int]:
        """Predict whether the input data points are inliers (+1) or outliers (-1)."""
        return self.model.predict(X)
    
    def _init_db_connection(self) -> None:
        """Dummy method for database connection initialization."""
        pass

    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float]:

        """
        
        ********************

        Approximate probabilities for One-Class SVM using the decision function.

        Args:
            X: Input data.

        Returns:
            Probabilities for each data point.
        """
        decision_scores = self.model.decision_function(X)
        # Normalize decision scores to [0, 1] range
        min_score = decision_scores.min()
        max_score = decision_scores.max()
        probabilities = (decision_scores - min_score) / (max_score - min_score)
        return probabilities

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        """Evaluate the model using the fraction of correctly classified points."""
        predictions = self._predict(X)
        return (predictions == y).mean()

    def _set_params(self, **params: Any) -> None:
        """Update the hyperparameters of the One-Class SVM model."""
        if "nu" in params:
            self.model.nu = params["nu"]
        if "gamma" in params:
            self.model.gamma = params["gamma"]
        if "kernel" in params:
            self.model.kernel = params["kernel"]

    def get_hyperparameters(self) -> Dict[str, Any]:
        """Return the current hyperparameters of the model."""
        return {
            "nu": self.model.nu,
            "gamma": self.model.gamma,
            "kernel": self.model.kernel,
        }

    def _optimizer(self, X: NDArray[Any], y: NDArray[Any]) -> Tuple[Dict[str, Any], float]:
        """
        Optimize the hyperparameters of the One-Class SVM model using grid search.

        Args:
            X: Training data.
            y: Labels (not used for One-Class SVM).

        Returns:
            best_params: The best hyperparameters found.
            best_score: The best score achieved with the best hyperparameters.
        """
        # Define the grid
        param_grid = ParameterGrid({
            "nu": np.linspace(0.01, 0.5, 10),
            "gamma": ["scale", "auto"],
            "kernel": ["linear", "rbf", "poly", "sigmoid"]
        })

        best_score = -np.inf
        best_params = {}

        for params in param_grid:
            self._set_params(**params)
            self._fit_train(X, y)
            score = self.model.score_samples(X).mean()  # Use mean anomaly score as a metric
            if score > best_score:
                best_score = score
                best_params = params

        return best_params, best_score


# Main function for testing
if __name__ == "__main__":
    # Generate synthetic data
    rng = np.random.RandomState(42)
    X_train = 0.3 * rng.randn(100, 2)  # Training data (inliers)
    X_test = 0.3 * rng.randn(20, 2)    # Test data (inliers)
    X_outliers = rng.uniform(low=-4, high=4, size=(20, 2))  # Outliers

    # Combine test data and outliers
    X_test_combined = np.vstack([X_test, X_outliers])

    # Initialize and train the classifier
    classifier = OneClassSVMClassifier()
    classifier._fit_train(X_train, None)

    # Predict on the test data
    predictions = classifier._predict(X_test_combined)
    probabilities = classifier._predict_proba(X_test_combined)

    # Print results
    print("Predictions for test data and outliers:")
    print(predictions)
    print("\nProbabilities for test data and outliers:")
    print(probabilities)