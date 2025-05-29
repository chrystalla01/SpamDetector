

from numpy import float64, int_
from numpy.typing import NDArray
import torch.utils
import torch.utils.data
from src.classifier.base import AbstractClassifier
from skopt.space import Integer, Real


import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.metrics import accuracy_score
import numpy as np
from typing import Any, Dict, Optional, Self

class MetaMLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super().__init__()
        layers = []

        # Input layer
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(nn.ReLU())

        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())

        # Output layer
        layers.append(nn.Linear(hidden_size, output_size))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class MetaClassifier(AbstractClassifier):
    def __init__(self, input_size=100, hidden_size=64, num_layers=1, num_epochs=10,
                 batch_size=32, learning_rate=0.001, random_state=99, device='cpu'):
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.device = torch.device('cuda' if torch.cuda.is_available() and device=='cuda' else 'cpu')
        
    def fit(self, X, y) -> Self:
        """Method to train the classifier on passed in data and labels
        
        Args:
            X (NDArray[Any]): array of training data (email vectors)
            y (NDArray[Any]): array of training data labels (true (spam) and false (ham) values) 
            
        Returns:
            Self : Trained instance of this concrete classifier
        """
        
        self._fit_universal_init()
        self._fit_init()
        self._initialized = True
        
        # Necessary check to convert passed in variation of list to numpy arrays
        X, y = check_X_y(X, y, accept_sparse=False)
        
        self.n_features_in_ = X.shape[1] # self.n_features_in_ is *necessary* to assign
        
        # Discover unique class labels for DESLib
        self.classes_ = unique_labels(y)
        
        # Call fit training implementation delegated to concrete classifier
        return self._fit_train(X, y)

    def _fit_init(self):
        self.model_ = MetaMLP(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=2,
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

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)

    def _set_params(self, **params):
        for param, value in params.items():
            if hasattr(self, param):
                # Convert NumPy scalar types to native Python types
                if isinstance(value, (np.integer, np.int64, np.int32)):
                    value = int(value)
                elif isinstance(value, (np.floating, np.float64, np.float32)):
                    value = float(value)
                setattr(self, param, value)
        return self

    def _optimizer(self, hyperparameters: Dict[str, Any]) -> Optional[float]:
        if hyperparameters.get("hidden_size", 0) <= 0:
            return 0.1
        return None
    
    
if __name__ == "__main__":
    from src.classifier.trainer.pipeline import MetavoterBayesianPipeline
    from src.classifier.trainer.pipeline import MetavoterOptimizerlessPipeline
    
    ## Set Hyperparameter space 
    #hyperparameter_space = [
    #        Integer(64, 128, prior='log-uniform', name='hidden_size'),
    #        Integer(2, 3, prior='log-uniform', name='num_layers'),
    #        Integer(16, 32, prior='log-uniform', name='batch_size'),
    #        Integer(10, 200, prior='log-uniform', name='num_epochs'),
    #        Real(0.001, 4, prior='log-uniform', name='learning_rate')
    #    ]
    
    # Pass hyperparam space and any classifier specific params
    classifier = MetaClassifier(random_state=99, hidden_size=512, num_layers=5, num_epochs=100, batch_size=128, learning_rate=1e-3)
    
    # Call trainer
    #MetavoterBayesianPipeline(hyperparameter_space=hyperparameter_space, classifier=classifier, invalid_param_penalty = 0.14, n_calls=10).train()
    MetavoterOptimizerlessPipeline(classifier=classifier).train()