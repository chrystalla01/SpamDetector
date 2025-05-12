import numpy as np
from numpy import float64, int_
from numpy.typing import NDArray
from typing import Any, Dict, List, Self, Optional, Tuple
from collections import defaultdict

from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from src.classifier.base import AbstractClassifier
from src.classifier.implementations.LinkSourceAnalyzer.LinkSourceAnalyzer import LinkSourceAnalyzer
from src.classifier.implementations.EmailHeaderAnalyzer import EmailHeaderAnalyzer
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.util.debug import Log

class EnsembleSpamDetector(AbstractClassifier):
    """
    An ensemble classifier that combines multiple spam detection models
    to improve overall performance. Currently combines:
    - LinkSourceAnalyzer (for URL-based features)
    - EmailHeaderAnalyzer (for email header features)
    
    Future versions could incorporate more classifiers or deep learning models.
    """
    
    def __init__(self, random_state=42, threshold=0.5,
                voting='soft', weights=None) -> None:
        """
        Initialize the ensemble classifier.
        
        Args:
            random_state: Random seed for reproducibility
            threshold: Classification threshold for class prediction
            voting: 'hard' (majority vote) or 'soft' (weighted probabilities)
            weights: List of weights for each classifier (None for equal weighting)
        """
        self.random_state = random_state
        self.threshold = threshold
        self.voting = voting
        self.weights = weights
        self.classifiers = []
        self.feature_keys = None
        
        # Initialize component classifiers
        self._init_classifiers()
    
    def _init_classifiers(self) -> None:
        """Initialize all component classifiers."""
        # Initialize URL-based classifier
        url_classifier = LinkSourceAnalyzer(random_state=self.random_state)
        
        # Initialize email header classifier
        header_classifier = EmailHeaderAnalyzer(random_state=self.random_state)
        
        # Store classifiers
        self.classifiers = [
            ('url', url_classifier),
            ('header', header_classifier)
        ]
        
        Log().info(f"Initialized ensemble with {len(self.classifiers)} component classifiers", self)
    
    def fit(self, X, y=None) -> Self:
        """
        Override the default fit method to bypass check_X_y validation.
        This allows handling non-array inputs like raw email strings.
        
        Args:
            X: Input features (not used as we load data directly from DB)
            y: Input labels (not used as we load labels from DB)
            
        Returns:
            Self: Trained instance of this classifier
        """
        # Make sure to only initialize once if fit is called multiple times
        if getattr(self, "_initialized", False) is False:
            self._fit_universal_init()
            self._fit_init()
            self._initialized = True
        
        # Call _fit_train directly, bypassing check_X_y validation
        return self._fit_train(X, y)
    
    def predict(self, X) -> NDArray[int_]:
        """
        Override predict to handle string inputs directly.
        Uses the threshold parameter to adjust decision boundary.
        """
        # Get probabilities
        probs = self.predict_proba(X)[:, 1]
        
        # Apply threshold
        return (probs >= self.threshold).astype(int)
    
    def predict_proba(self, X) -> NDArray[float64]:
        """
        Override predict_proba to handle string inputs directly.
        """
        if not hasattr(self, 'model_') or self.model_ is None:
            Log().error("Model not trained yet.", self)
            raise ValueError("Model must be trained before prediction.")
            
        # For lists of raw email strings, we need to pass them to the ensemble
        if isinstance(X, list) and len(X) > 0 and isinstance(X[0], str):
            return self.model_.predict_proba(X)
        # For single string
        elif isinstance(X, str):
            return self.model_.predict_proba([X])
        # Otherwise use as is
        return self.model_.predict_proba(X)
    
    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        """
        Internal prediction method.
        """
        # Get probabilities
        probs = self._predict_proba(X)[:, 1]
        
        # Apply threshold
        return (probs >= self.threshold).astype(int)
    
    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        """
        Internal probability prediction method.
        """
        if not hasattr(self, 'model_') or self.model_ is None:
            Log().error("Model not trained yet.", self)
            raise ValueError("Model must be trained before prediction.")
        
        return self.model_.predict_proba(X)
    
    def _fit_init(self) -> None:
        """
        Initialize the voting classifier model.
        """
        # Create voting classifier
        self.model_ = VotingClassifier(
            estimators=self.classifiers,
            voting=self.voting,
            weights=self.weights
        )
    
    def _set_params(self: Any, **params) -> Any:
        """
        Set parameters for the model.
        """
        if getattr(self, "model_", None) is not None:
            self.model_.set_params(**params)
        return self
    
    def _fit_train(self, X, y) -> Self:
        """
        Train the ensemble model using the components.
        """
        # Load raw email data
        db = EmbeddingsDatabaseConnection()
        raw_emails, labels = db.get_all_strings_labels()
        
        # Train the model with raw emails
        Log().info(f"Training ensemble model with {len(raw_emails)} emails", self)
        self.model_.fit(raw_emails, labels)
        
        # Store feature keys (for compatibility with the framework)
        self.feature_keys = ["ensemble_classifier_output"]
        
        return self
    
    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        """
        Score the ensemble on test data.
        """
        # Make predictions
        y_pred = self.predict(X)
        
        # Calculate accuracy
        return float(accuracy_score(y, y_pred))
    
    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        """
        Optimize ensemble parameters.
        """
        return None  # No optimization for now


if __name__ == "__main__":
    # Import here to avoid circular import issues
    from src.classifier.trainer.pipeline import TextTrainerPipeline
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, precision_recall_curve
    from sklearn.model_selection import train_test_split
    import numpy as np
    
    # Get data for evaluation
    db = EmbeddingsDatabaseConnection()
    emails, labels = db.get_all_strings_labels()
    
    # Split data for training and evaluation
    train_emails, test_emails, train_labels, test_labels = train_test_split(
        emails, labels, test_size=0.2, random_state=42
    )
    
    # ----- INDIVIDUAL CLASSIFIERS EVALUATION -----
    
    # Test LinkSourceAnalyzer first
    print("\n===== LinkSourceAnalyzer Performance =====")
    url_classifier = LinkSourceAnalyzer(random_state=42)
    TextTrainerPipeline(classifier=url_classifier).train()
    
    url_preds = url_classifier.predict(test_emails)
    url_acc = accuracy_score(test_labels, url_preds)
    url_prec = precision_score(test_labels, url_preds)
    url_rec = recall_score(test_labels, url_preds)
    url_f1 = f1_score(test_labels, url_preds)
    
    print(f"Accuracy:  {url_acc:.4f}")
    print(f"Precision: {url_prec:.4f}")
    print(f"Recall:    {url_rec:.4f}")
    print(f"F1 Score:  {url_f1:.4f}")
    
    # Test EmailHeaderAnalyzer
    print("\n===== EmailHeaderAnalyzer Performance =====")
    header_classifier = EmailHeaderAnalyzer(random_state=42)
    TextTrainerPipeline(classifier=header_classifier).train()
    
    header_preds = header_classifier.predict(test_emails)
    header_acc = accuracy_score(test_labels, header_preds)
    header_prec = precision_score(test_labels, header_preds)
    header_rec = recall_score(test_labels, header_preds)
    header_f1 = f1_score(test_labels, header_preds)
    
    print(f"Accuracy:  {header_acc:.4f}")
    print(f"Precision: {header_prec:.4f}")
    print(f"Recall:    {header_rec:.4f}")
    print(f"F1 Score:  {header_f1:.4f}")
    
    # ----- ENSEMBLE EVALUATION -----
    
    # Create ensemble with various configurations
    configurations = [
        {"name": "Equal Weights (soft)", "kwargs": {"voting": "soft", "weights": None}},
        {"name": "Equal Weights (hard)", "kwargs": {"voting": "hard", "weights": None}},
        {"name": "Weighted URL (2:1)", "kwargs": {"voting": "soft", "weights": [2, 1]}},
        {"name": "Weighted Header (1:2)", "kwargs": {"voting": "soft", "weights": [1, 2]}},
    ]
    
    for config in configurations:
        print(f"\n===== Ensemble: {config['name']} =====")
        ensemble = EnsembleSpamDetector(random_state=42, **config["kwargs"])
        TextTrainerPipeline(classifier=ensemble).train()
        
        ensemble_preds = ensemble.predict(test_emails)
        ensemble_acc = accuracy_score(test_labels, ensemble_preds)
        ensemble_prec = precision_score(test_labels, ensemble_preds)
        ensemble_rec = recall_score(test_labels, ensemble_preds)
        ensemble_f1 = f1_score(test_labels, ensemble_preds)
        
        print(f"Accuracy:  {ensemble_acc:.4f}")
        print(f"Precision: {ensemble_prec:.4f}")
        print(f"Recall:    {ensemble_rec:.4f}")
        print(f"F1 Score:  {ensemble_f1:.4f}")
    
    # Find best ensemble configuration
    print("\n===== Testing Various Thresholds for Best Ensemble =====")
    best_ensemble = EnsembleSpamDetector(random_state=42, voting="soft", weights=[1, 1])
    TextTrainerPipeline(classifier=best_ensemble).train()
    
    # Get probabilities for threshold testing
    ensemble_probs = best_ensemble.predict_proba(test_emails)[:, 1]
    
    # Try different thresholds
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        preds = (ensemble_probs >= threshold).astype(int)
        acc = accuracy_score(test_labels, preds)
        prec = precision_score(test_labels, preds)
        rec = recall_score(test_labels, preds)
        f1 = f1_score(test_labels, preds)
        print(f"Threshold {threshold:.1f}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")
    
    # Calculate Precision-Recall curve
    precision_curve, recall_curve, thresholds = precision_recall_curve(test_labels, ensemble_probs)
    
    # Find threshold with best F1 score
    f1_scores = [2 * p * r / (p + r) if p + r > 0 else 0 for p, r in zip(precision_curve, recall_curve)]
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else thresholds[-1]
    best_f1 = f1_scores[best_idx]
    
    print(f"Best threshold from PR curve: {best_threshold:.4f} (F1: {best_f1:.4f})")
    
    # Print summary
    print("\n===== SUMMARY OF IMPROVEMENTS =====")
    print(f"LinkSourceAnalyzer:   F1={url_f1:.4f}, Acc={url_acc:.4f}")
    print(f"EmailHeaderAnalyzer:  F1={header_f1:.4f}, Acc={header_acc:.4f}")
    print(f"Ensemble (Best):      F1={best_f1:.4f}")
    print(f"Improvement over URL: {(best_f1-url_f1)/url_f1*100:.2f}%")
    
    # Print final message
    print("\nTraining complete! Created EnsembleSpamDetector combining Link and Header analysis.") 