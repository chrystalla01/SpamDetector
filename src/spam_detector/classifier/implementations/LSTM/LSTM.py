from typing import Any, Dict, Self, List
import numpy as np
from numpy.typing import NDArray
from sklearn.base import check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.metrics import accuracy_score
from spam_detector.classifier.base import AbstractClassifier
from keras import Sequential
from keras_preprocessing.text import Tokenizer
from keras_preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.optimizers import Adam


class LSTMClassifier(AbstractClassifier):
    def __init__(
            self,
            max_len: int = 100,
            vocab_size: int = 20000,
            embed_dim: int = 128,
            lstm_units: int = 64,
            batch_size: int = 32,
            epochs: int = 5,
            learning_rate: float = 1e-3,
            random_state: int = 42
    ) -> None:
        # hyperparameters
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.lstm_units = lstm_units
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.random_state = random_state

        # placeholders
        self.tokenizer: Tokenizer
        self.model_: Sequential

    def fit(self, X: List[str], y: List[int]) -> Self:
        """Bypass check_X_y for raw-text inputs, but still hook into AbstractClassifier."""
        # init once
        if not getattr(self, "_initialized", False):
            self._fit_universal_init()
            self._fit_init()
            self._initialized = True

        # discover classes & n_features_in_
        y_arr = np.asarray(y, dtype="int32")
        self.classes_ = unique_labels(y_arr)
        self.n_features_in_ = self.max_len

        # delegate to protected train
        return self._fit_train(X, y_arr)

    def predict(self, X: List[str]) -> NDArray[int]:
        """Accept raw-text lists directly."""
        check_is_fitted(self)
        #X = self._preprocess_input(X)
        return self._predict(X)

    def predict_proba(self, X: List[str]) -> NDArray[np.float64]:
        check_is_fitted(self)
        #X = self._preprocess_input(X)
        return self._predict_proba(X)

    def _fit_init(self) -> None:
        # no-op here; everything done in _fit_train
        pass

    def _fit_train(self, X: List[str], y: np.ndarray) -> Self:
        # build or reuse tokenizer
        texts = list(X)
        if not hasattr(self, "tokenizer"):
            self.tokenizer = Tokenizer(num_words=self.vocab_size, oov_token="<OOV>")
            self.tokenizer.fit_on_texts(texts)

        # tokenize & cap out-of-vocab to index 1
        seqs = self.tokenizer.texts_to_sequences(texts)
        capped = [
            [(tok if 0 < tok < self.vocab_size else 1) for tok in seq]
            for seq in seqs
        ]
        X_pad = pad_sequences(capped, maxlen=self.max_len, padding="post", truncating="post")

        # build fresh model each fit
        num_classes = len(self.classes_)
        model = Sequential(name="lstm_classifier")
        model.add(Embedding(self.vocab_size, self.embed_dim, input_length=self.max_len))
        model.add(LSTM(self.lstm_units))
        model.add(Dense(num_classes, activation="softmax"))
        model.compile(
            loss="sparse_categorical_crossentropy",
            optimizer=Adam(learning_rate=self.learning_rate),
            metrics=["accuracy"]
        )
        self.model_ = model

        # train
        model.fit(
            X_pad, y,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_split=0.1,
            verbose=2
        )
        return self

    def _predict(self, X: List[str]) -> np.ndarray:
        texts = list(X)
        seqs = self.tokenizer.texts_to_sequences(texts)
        capped = [
            [(tok if 0 < tok < self.vocab_size else 1) for tok in seq]
            for seq in seqs
        ]
        X_pad = pad_sequences(capped, maxlen=self.max_len, padding="post", truncating="post")
        probs = self.model_.predict(X_pad, batch_size=self.batch_size)
        return np.argmax(probs, axis=1)

    def _predict_proba(self, X: List[str]) -> np.ndarray:
        texts = list(X)
        seqs = self.tokenizer.texts_to_sequences(texts)
        capped = [
            [(tok if 0 < tok < self.vocab_size else 1) for tok in seq]
            for seq in seqs
        ]
        X_pad = pad_sequences(capped, maxlen=self.max_len, padding="post", truncating="post")
        return self.model_.predict(X_pad, batch_size=self.batch_size)

    def score(self, X: List[str], y: List[int]) -> float:
        preds = self._predict(X)
        return float(np.mean(preds == np.asarray(y, dtype="int32")))

    def _set_params(self, **params) -> Self:
        # update hyperparams; next call to fit will rebuild
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def _optimizer(self, hyperparameters: Dict[str, Any]) -> float | None:
        return None  # no custom penalty

    def _get_state_hook(self, state) -> None:
        pass

    def _set_state_hook(self, state) -> None:
        pass


if __name__ == "__main__":
    from skopt.space import Integer, Real
    from spam_detector.classifier.trainer.pipeline import TextTrainerPipeline

    hyperparameter_space = [
        Integer(50, 200,      name="max_len"),
        Integer(10000, 50000, name="vocab_size"),
        Integer(50, 300,      name="embed_dim"),
        Integer(32, 128,      name="lstm_units"),
        Integer(5, 20,        name="epochs"),
        Real(1e-4, 1e-2,      prior="log-uniform", name="learning_rate"),
    ]

    clf = LSTMClassifier(random_state=99)
    pipeline = TextTrainerPipeline(
        classifier=clf)
    pipeline.train()
