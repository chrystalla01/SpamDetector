import sys
import os

from skopt.space import Categorical, Real

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

print(sys.path)

from sklearn.svm import OneClassSVM
from sklearn.model_selection import ParameterGrid
from typing import Any, Dict, Tuple
from numpy.typing import NDArray
import numpy as np

from spam_detector.classifier.base import AbstractClassifier

class OneClassSVMClassifier(AbstractClassifier[Any]):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the classifier and call the init hook."""
        super().__init__(*args, **kwargs)
        self._init_hook(*args, **kwargs)
        self._serialized_file_path = os.path.join(
            os.path.dirname(__file__), "OneClassSVMClassifier.pkl"
        )

    def _init_hook(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the One-Class SVM model with default parameters."""
        self.model = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)
        # Define hyperparameter space using skopt space objects
        self.hyperparameter_space = [
            Real(0.01, 0.5, prior="uniform", name="nu"),  # Continuous parameter
            Categorical(["scale", "auto"], name="gamma"),   # Categorical parameter
            Categorical(["linear", "rbf", "poly", "sigmoid"], name="kernel")  # Categorical parameter
        ]

    def _fit_init(self) -> None:
        """Hook for initialization during the fit process."""

        pass

    def _fit_train(self, X: NDArray[Any], y: NDArray[Any]) -> "OneClassSVMClassifier":
        """Train the One-Class SVM model on the input data."""
        self.model.fit(X)
        return self

    def _predict(self, X: NDArray[Any]) -> NDArray[int]: # type: ignore
        """Predict whether the input data points are inliers (+1) or outliers (-1)."""
        return self.model.predict(X)

    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float]: # type: ignore
        """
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

    def _optimizer(self, X: NDArray[Any], y: NDArray[Any] = None) -> Tuple[Dict[str, Any], float]:
        """
        Optimize the hyperparameters of the One-Class SVM model using grid search.
    
        Args:
            X: Training data.
            y: Labels (not used for One-Class SVM).
    
        Returns:
            best_params: The best hyperparameters found.
            best_score: The best score achieved with the best hyperparameters.
        """
        # This method iterates over a grid built with ParameterGrid.
        from sklearn.model_selection import ParameterGrid

        # Using the skopt space objects: convert them to a dictionary required by ParameterGrid.
        param_dict = {
            "nu": [0.01, 0.1, 0.3, 0.5],
            "gamma": ["scale", "auto"],
            "kernel": ["linear", "rbf", "poly", "sigmoid"]
        }
        grid = ParameterGrid(param_dict)

        best_score = -np.inf
        best_params = {}

        for params in grid:
            self._set_params(**params)
            self._fit_train(X, y)
            score = self.model.score_samples(X).mean()  # Using mean anomaly score as metric
            if score > best_score:
                best_score = score
                best_params = params

        return best_params, best_score

    # Public wrapper methods if not provided by the abstract base:
    def fit(self, X: NDArray[Any], y: NDArray[Any] = None) -> "OneClassSVMClassifier":
        """Public fit that uses the internal _fit_train method."""
        self._fit_init()
        return self._fit_train(X, y)

    def predict(self, X: NDArray[Any]) -> NDArray[int]: # type: ignore
        """Public predict method."""
        return self._predict(X)

    def predict_proba(self, X: NDArray[Any]) -> NDArray[float]: # type: ignore
        """Public predict_proba method."""
        return self._predict_proba(X)
    
    def _init_db_connection(self):
        # This classifier does not use a DB connection
        pass


# Main function for testing pipeline integration
if __name__ == "__main__":
    # Generate synthetic data for a quick test
    rng = np.random.RandomState(42)
    X_train = 0.3 * rng.randn(100, 2)  # Training data (inliers)
    X_test = 0.3 * rng.randn(20, 2)    # Test data (inliers)
    X_outliers = rng.uniform(low=-4, high=4, size=(20, 2))  # Outliers

    # Combine test data and outliers
    X_test_combined = np.vstack([X_test, X_outliers])

    # --- Pipeline Integration ---
    # Instead of directly training the classifier via _fit_train, we load the project’s pipeline.
    try:
        from spam_detector.classifier.trainer.pipeline import BayesianSbertTrainerPipeline
        # Initialize the classifier
        classifier = OneClassSVMClassifier()
        # Create an instance of the pipeline with the classifier and its hyperparameter space.
        pipeline = BayesianSbertTrainerPipeline(
            classifier=classifier,
            hyperparameter_space=classifier.hyperparameter_space,
            n_jobs=4
        )
        # Train using the pipeline; the pipeline loads and processes the correct data.
        pipeline.train()
    except ImportError:
        # Fallback if the pipeline module cannot be found:
        print("Pipeline module not found – performing a direct fit as a fallback.")
        classifier = OneClassSVMClassifier()
        classifier.fit(X_train, None)

    # Predict on the test data through the classifier interface
    predictions = classifier.predict(X_test_combined)
    probabilities = classifier.predict_proba(X_test_combined)

    # Print results
    print("Predictions for test data and outliers:")
    print(predictions)
    print("\nProbabilities for test data and outliers:")
    print(probabilities)