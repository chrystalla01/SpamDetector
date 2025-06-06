import os
import sys
import numpy as np
from numpy import float64, int_
from numpy.typing import NDArray
from typing import Any, Dict, Self

import tensorflow as tf
from transformers import AlbertTokenizer, TFAlbertForSequenceClassification
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.multiclass import unique_labels
from skopt.space import Integer, Categorical, Real

from spam_detector.classifier.base import AbstractClassifier
from spam_detector.database.classifier_performance_db_connection import ClassifierPerformanceDatabaseConnection
from spam_detector.util.debug import Log

tf.config.threading.set_inter_op_parallelism_threads(6)
tf.config.threading.set_intra_op_parallelism_threads(6)  

class BertClassifier(AbstractClassifier):
    """ALBERT-based classifier for spam detection."""
    
    def __init__(self, model_name: str = "albert-base-v2", num_labels: int = 2, 
                 learning_rate: float = 1e-4, batch_size: int = 16, epochs: int = 2,
                 max_length: int = 128, random_state: int | None = None,
                 predict_batch_size: int | None = None) -> None:
        
        """
        Args:
            model_name: Name of the ALBERT model to use
            num_labels: Number of output labels
            learning_rate: Learning rate for training
            batch_size: Batch size for training
            epochs: Number of training epochs
            max_length: Maximum length of the tokenized input
            random_state: Random seed for reproducibility
            predict_batch_size: Batch size for prediction (defaults to training batch_size if None)
        """
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.learning_rate = float(learning_rate)
        self.batch_size = batch_size
        self.predict_batch_size = predict_batch_size or batch_size
        self.epochs = epochs
        self.max_length = max_length
        self.random_state = random_state
        self.model_ = None
        self.tokenizer_ = None
        self.classes_ = None
        
    def fit(self, X, y) -> Self:
        """
        Args:
            X: Training texts
            y: Training labels
            
        Returns:
            Self: The trained estimator instance
        """
        self._fit_universal_init()
        self._fit_init()
        self._initialized = True
        
        y = np.asarray(y)

        self.classes_ = unique_labels(y)
        
        # Need this dummy value for scikit-learn
        self.n_features_in_ = 1
        
        return self._fit_train(X, y)
    
    def predict(self, X) -> NDArray[int_]:
        """
        Args:
            X: Input texts
            
        Returns:
            Predicted class labels
        """
        check_is_fitted(self, ['model_', 'tokenizer_', 'classes_'])
        #X = self._preprocess_input(X)
        return self._predict(X)

    def predict_proba(self, X) -> NDArray[float64]:
        """
        Args:
            X: Input texts
            
        Returns:
            Class probabilities
        """
        check_is_fitted(self, ['model_', 'tokenizer_', 'classes_'])
        #X = self._preprocess_input(X)
        return self._predict_proba(X)

    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        """Predict class labels for X.
        
        Args:
            X: Input texts
            
        Returns:
            Predicted class labels
        """
        check_is_fitted(self, ['model_', 'tokenizer_', 'classes_'])
        
        if isinstance(X, str):
            X = [X]
        elif hasattr(X, 'tolist'):
            X = X.tolist()
        else:
            X = list(X)
        
        # Create dataset for batched prediction
        dataset = tf.data.Dataset.from_tensor_slices(X)
        dataset = dataset.batch(self.predict_batch_size)
        
        all_predictions = []
        for batch in dataset:
            # Tokenize the batch
            inputs = self.tokenizer_(
                [text.decode('utf-8') if isinstance(text, bytes) else str(text) for text in batch.numpy()],
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="tf"
            )
            
            # Get predictions
            outputs = self.model_(inputs)
            logits = outputs.logits
            predictions = tf.argmax(logits, axis=1).numpy()
            all_predictions.extend(predictions)
            
        return np.array(all_predictions)

    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        """Predict class probabilities for X.
        
        Args:
            X: Input texts
            
        Returns:
            Class probabilities
        """
        check_is_fitted(self, ['model_', 'tokenizer_', 'classes_'])
        
        if isinstance(X, str):
            X = [X]
        elif hasattr(X, 'tolist'):
            X = X.tolist()
        else:
            X = list(X)
        
        dataset = tf.data.Dataset.from_tensor_slices(X)
        dataset = dataset.batch(self.predict_batch_size)
        
        all_probas = []
        for batch in dataset:
            # Tokenize the batch
            inputs = self.tokenizer_(
                [text.decode('utf-8') if isinstance(text, bytes) else str(text) for text in batch.numpy()],
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="tf"
            )
            
            outputs = self.model_(inputs)
            logits = outputs.logits
            probas = tf.nn.softmax(logits, axis=1).numpy()
            all_probas.extend(probas)
            
        return np.array(all_probas)

    def _fit_init(self) -> None:
        self.tokenizer_ = AlbertTokenizer.from_pretrained(self.model_name)
        self.model_ = TFAlbertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels
        )
        
        # Optimizer with gradient clipping to prevent gradient explosion
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=self.learning_rate,
            weight_decay=0.01,
            clipnorm=1.0
        )
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self.model_.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    def _set_params(self, **params) -> Self:

        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        
        if getattr(self, "model_", None) is not None:
            if any(param in params for param in ['model_name', 'num_labels', 'learning_rate']):
                self._fit_init()
        return self

    def _fit_train(self, X, y) -> Self:
        """Train the model on the given data.
        
        Args:
            X: Training texts
            y: Training labels
            
        Returns:
            Self: The trained estimator instance
        """
        # Tokenization
        tokenized_inputs = self.tokenizer_(
            list(X),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="tf"
        )
        
        # TensorFlow dataset
        dataset = tf.data.Dataset.from_tensor_slices((
            dict(tokenized_inputs),
            y
        ))
        
        # Shuffling
        if self.random_state is not None:
            dataset = dataset.shuffle(len(X), seed=self.random_state, reshuffle_each_iteration=False)
        
        train_dataset = dataset.batch(self.batch_size)
        
        # Add stability callbacks that don't require validation data
        callbacks = [
            # Stop training if loss becomes NaN or inf
            tf.keras.callbacks.TerminateOnNaN()
        ]
        
        self.model_.fit(
            train_dataset,
            epochs=self.epochs,
            callbacks=callbacks,
            verbose=1  # Add verbose output to see training progress
        )
        
        self.set_data_type("text")
        
        return self

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        """Return the mean accuracy on the given test data and labels.
        
        Args:
            X: Test texts
            y: True labels
            
        Returns:
            Mean accuracy
        """
        check_is_fitted(self, ['model_', 'tokenizer_', 'classes_'])
        predictions = self._predict(X)
        return float(np.mean(predictions == y))

    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        """Validate hyperparameters.
        
        Args:
            hyperparameters: Dictionary of hyperparameters to validate
            
        Returns:
            Penalty value if invalid, None if valid
        """
        if hyperparameters.get('learning_rate', 0) <= 0:
            return 0.1
        if hyperparameters.get('batch_size', 0) <= 0:
            return 0.1
        if hyperparameters.get('epochs', 0) <= 0:
            return 0.1
        return None

    def _get_state_hook(self, state) -> None:
        """Remove non-pickleable objects from state before saving."""
        if 'model_' in state and state['model_'] is not None:
            model_dir = os.path.join(self._performance_database_path, "albert_model")
            os.makedirs(model_dir, exist_ok=True)
            self.model_.save_pretrained(model_dir)
            state['model_path_'] = model_dir
            del state['model_']
            
        if 'tokenizer_' in state and state['tokenizer_'] is not None:
            tokenizer_dir = os.path.join(self._performance_database_path, "albert_tokenizer")
            os.makedirs(tokenizer_dir, exist_ok=True)
            self.tokenizer_.save_pretrained(tokenizer_dir)
            state['tokenizer_path_'] = tokenizer_dir
            del state['tokenizer_']

    def load(self) -> Self:
        """Load model directly from TensorFlow native format NOT pickle."""
        module_file = sys.modules[self.__class__.__module__].__file__
        if module_file is None:
            raise ValueError(f"Module file not found for the class: {self.__class__.__name__}")

        module_abs_dir = os.path.dirname(os.path.abspath(module_file))
        data_dir = os.path.join(module_abs_dir, "data")
        
        model_dir = os.path.join(data_dir, "albert_model")
        tokenizer_dir = os.path.join(data_dir, "albert_tokenizer")
        
        serialized_file_path = os.path.join(data_dir, f"{self.__class__.__name__}.pkl")
        
        if not os.path.exists(model_dir) or not os.path.exists(tokenizer_dir):
            raise FileNotFoundError(f"TensorFlow model or tokenizer directories not found in {data_dir}")
        
        # Load model and tokenizer from TensorFlow native format
        self.model_ = TFAlbertForSequenceClassification.from_pretrained(model_dir)
        self.tokenizer_ = AlbertTokenizer.from_pretrained(tokenizer_dir)
        
        # Only compile if the model is not already compiled
        try:
            # Will fail if already compiled
            optimizer = tf.keras.optimizers.AdamW(
                learning_rate=self.learning_rate,
                weight_decay=0.01,
                clipnorm=1.0
            )
            loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            self.model_.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        except (ValueError, TypeError) as e:
            Log().debug(f"Albert model compilation skipped {e}")
        
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = 1
        
        self._performance_database_path = data_dir
        self._serialized_file_path = serialized_file_path
        self.performance_database_connection_ = ClassifierPerformanceDatabaseConnection(
            data_dir,
            self.__class__.__name__ + "_perf"
        )
        
        #self.set_data_type("RawText")
        
        Log().debug(f"Loaded TensorFlow model from: {model_dir}")
        Log().debug(f"Loaded tokenizer from: {tokenizer_dir}")
        
        return self

    def _set_state_hook(self, state) -> None:
        """Restore non-pickleable objects after loading."""
        if hasattr(state, '__dict__'):
            state_dict = state.__dict__
        else:
            state_dict = state
            
        if 'model_path_' in state_dict and os.path.exists(state_dict['model_path_']):
            self.model_ = TFAlbertForSequenceClassification.from_pretrained(state_dict['model_path_'])
            
            learning_rate = state_dict.get('learning_rate', 1e-4)
            
            optimizer = tf.keras.optimizers.AdamW(
                learning_rate=learning_rate,
                weight_decay=0.01,
                clipnorm=1.0  # Gradient clipping
            )
            loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            self.model_.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
            
        if 'tokenizer_path_' in state_dict and os.path.exists(state_dict['tokenizer_path_']):
            self.tokenizer_ = AlbertTokenizer.from_pretrained(state_dict['tokenizer_path_'])

if __name__ == "__main__":
    from spam_detector.classifier.trainer.pipeline import TextTrainerPipeline
    
    hyperparameter_space = [
        Categorical(['albert-base-v2'], name='model_name'),
        Real(1e-5, 5e-5, prior='log-uniform', name='learning_rate'), 
        Integer(8, 16, name='batch_size'),  
        Integer(2, 4, name='epochs')
    ]
    
    classifier = BertClassifier(
        learning_rate=2e-5, 
        batch_size=16,      
        epochs=3,           
        max_length=128,  
        random_state=42
    )

    pipeline = TextTrainerPipeline(
        classifier=classifier)
    pipeline.train()