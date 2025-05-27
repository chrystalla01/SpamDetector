

from numpy import float64, int_
from numpy.typing import NDArray
import torch.utils
import torch.utils.data
from src.classifier.base import AbstractClassifier


import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.metrics import accuracy_score
import numpy as np
from typing import Any, Dict, Optional, Self

class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(SimpleRNN, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out


class RNNClassifier(AbstractClassifier):
    def __init__(self, input_size=100, hidden_size=64, num_layers=1, num_epochs=10,
                 batch_size=32, learning_rate=0.001, random_state=42):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _fit_init(self):
        self.model_ = SimpleRNN(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=self.n_classes_,
            num_layers=self.num_layers
        ).to(self.device)

        self.criterion_ = nn.CrossEntropyLoss()
        self.optimizer_ = optim.Adam(self.model_.parameters(), lr=self.learning_rate)

    def _fit_train(self, X, y):
        self._fit_init()
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model_.train()
        for epoch in range(self.num_epochs):
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                self.optimizer_.zero_grad()
                outputs = self.model_(batch_X)
                loss = self.criterion_(outputs, batch_y)
                loss.backward()
                self.optimizer_.step()
        return self

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.n_classes_ = len(np.unique(y))
        return self._fit_train(X, y)

    def _predict(self, X):
        self.model_.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model_(X_tensor)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
        return preds

    def _predict_proba(self, X):
        self.model_.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model_(X_tensor)
            probs = nn.functional.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return self._predict(X)

    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return self._predict_proba(X)

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)

    def _set_params(self, **params) -> Self:
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def _optimizer(self, hyperparameters: Dict[str, Any]) -> Optional[float]:
        if hyperparameters.get("hidden_size", 0) <= 0:
            return 0.1
        return None