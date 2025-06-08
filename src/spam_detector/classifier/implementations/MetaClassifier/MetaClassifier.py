import os
import numpy as np
from typing import Any, Dict, List, Optional, Self, Union
from numpy import float64, int_
from numpy.typing import NDArray
from lightgbm import LGBMClassifier
from spam_detector.classifier.base import AbstractClassifier
from skopt.space import Real, Integer, Categorical
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
import scipy.sparse as sp
from sklearn.metrics import accuracy_score
from sklearn.utils.validation import check_array

from spam_detector.classifier.implementations import LightGBM, MLP, XGBoost

class MetaClassifierLightGBM(LightGBM):
    
    def __init__(self, num_leaves: int = 31, max_depth: int = -1, learning_rate: float = 0.1, boosting_type: str = 'gbdt', n_estimators: int = 100, random_state: int = 42) -> None:
        super().__init__(num_leaves, max_depth, learning_rate, boosting_type, n_estimators, random_state)
        
class MetaclassifierNN(MLP):
    
    def __init__(self, hidden_layer_sizes=..., activation='relu', solver='adam', alpha=0.0001, learning_rate_init=0.001, max_iter=500, random_state=99, early_stopping=False) -> None:
        super().__init__(hidden_layer_sizes, activation, solver, alpha, learning_rate_init, max_iter, random_state, early_stopping)
        
class MetaclassifierXGBoost(XGBoost):
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6, subsample=1, colsample_bytree=1, use_label_encoder=False, eval_metric='logloss', random_state=99) -> None:
        super().__init__(n_estimators, learning_rate, max_depth, subsample, colsample_bytree, use_label_encoder, eval_metric, random_state)

class MetavoterKNORAU(MetaclassifierXGBoost):
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6, subsample=1, colsample_bytree=1, use_label_encoder=False, eval_metric='logloss', random_state=99) -> None:
        super().__init__(n_estimators, learning_rate, max_depth, subsample, colsample_bytree, use_label_encoder, eval_metric, random_state)


class MetavoterKNORAE(MetaclassifierXGBoost):
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6, subsample=1, colsample_bytree=1, use_label_encoder=False, eval_metric='logloss', random_state=99) -> None:
        super().__init__(n_estimators, learning_rate, max_depth, subsample, colsample_bytree, use_label_encoder, eval_metric, random_state)

        
class MetavoterKNORABI(MetaclassifierXGBoost):
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6, subsample=1, colsample_bytree=1, use_label_encoder=False, eval_metric='logloss', random_state=99) -> None:
        super().__init__(n_estimators, learning_rate, max_depth, subsample, colsample_bytree, use_label_encoder, eval_metric, random_state)

        
class MetavoterMETADES(MetaclassifierXGBoost):
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6, subsample=1, colsample_bytree=1, use_label_encoder=False, eval_metric='logloss', random_state=99) -> None:
        super().__init__(n_estimators, learning_rate, max_depth, subsample, colsample_bytree, use_label_encoder, eval_metric, random_state)


if __name__ == "__main__":
    from spam_detector.classifier.trainer.pipeline import MetavoterBayesianPipeline
    
    # LightGBM params
    #hyperparameter_space = [
    #    Integer(300, 800, name='num_leaves'),  
    #    Integer(30, 60, name='max_depth'),     
    #    Real(0.01, 0.3, prior='log-uniform', name='learning_rate'),
    #    Categorical(['gbdt'], name='boosting_type'), 
    #    Integer(10, 4000, name='n_estimators')
    #]
    
    # Neural Network parameters
    #hyperparameter_space = [
    #    Categorical([(256, 256, 256), (256, 512, 256)], name="hidden_layer_sizes"),
    #    Real(1e-5, 1e-1, prior='log-uniform', name="alpha"),
    #    Real(1e-4, 1e-1, prior='log-uniform', name="learning_rate_init"),
    #    Categorical(['relu', 'tanh'], name="activation"),
    #    Categorical(['lbfgs', 'adam', ], name="solver"),
    #    Integer(100, 700, name="max_iter")
    #]
    
    # XGBoost parameters
    hyperparameter_space = [
        Integer(50, 1000, name="n_estimators"),
        Real(0.01, 0.3, prior='log-uniform', name="learning_rate"),
        Integer(10, 50, name="max_depth"),
        Real(0.5, 1.0, name="subsample"),
        Real(0.5, 1.0, name="colsample_bytree")
    ]

    classifier = MetavoterKNORAE(random_state=99)
    # uncomment as needed
    #classifier = MetavoterKNORAU(random_state=99)
    #classifier = MetavoterKNORABI(random_state=99)
    #classifier = MetavoterMETADES(random_state=99)

    pipeline = MetavoterBayesianPipeline(
        classifier=classifier,
        hyperparameter_space=hyperparameter_space,
        invalid_param_penalty=0.14,
        n_calls=10
    )
    pipeline.train()