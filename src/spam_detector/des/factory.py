import gc
import sys
import os

# Types
from typing import Any, Dict, List, Literal, Type

import cloudpickle
import faiss
import numpy as np
from spam_detector.classifier.base import AbstractClassifier
from spam_detector.database.data_split_database_connection import DataSplitDatabaseConnection
from spam_detector.des.anomaly_detector import AnomalyDetector
from spam_detector.common.abstract_singleton import AbstractSingleton
from spam_detector.vectorizers.vectorizers import SBertEmbedder

#sys.path.append(os.path.join(os.path.dirname(__file__), '../../lib'))

# DES ensembles from DESLIB
from deslib.des import KNORAE
from deslib.des import KNORAU
from deslib.des import KNORABI
from deslib.des import METADES
from deslib.des import BaseDES

# Our Classifiers
from spam_detector.classifier.implementations import LogisticRegression
from spam_detector.classifier.implementations import LightGBM
from spam_detector.classifier.implementations import QDA
from spam_detector.classifier.implementations import MLP
from spam_detector.classifier.implementations import XGBoost
from spam_detector.classifier.implementations import SVM
from spam_detector.classifier.implementations import RandomForest
from spam_detector.classifier.implementations import ExtraTrees
from spam_detector.classifier.implementations import RuleBasedLinkClassifier
from spam_detector.classifier.implementations import RuleBased
from spam_detector.classifier.implementations import LSTM
from spam_detector.classifier.implementations import NaiveBayes
from spam_detector.classifier.implementations import BERT

from spam_detector.classifier.implementations import MetavoterKNORABI
from spam_detector.classifier.implementations import MetavoterKNORAE
from spam_detector.classifier.implementations import MetavoterKNORAU
from spam_detector.classifier.implementations import MetavoterMETADES

# utils
from spam_detector.util import PathUtil
from spam_detector.util import Log
from spam_detector.util import Timer

class DESFactory(AbstractSingleton):
    
    def _init_hook(self, *args: Any, **kwargs: Any) -> None:
        
        #self.FAISS_INDICES = {
        #    'e_2': '1WgTfKr_dMakXPIuXxNle4BGGrsnZ5vqz',
        #    'brute_2': '19zuPp1ymwqF8NcdhDBCqv9c8LnXuxuQ6',
        #    'metades_5': '12yzlwoZcs9t8nstMWKF24Izw54x2MVBU',
        #    'bi_3': '1jQpvE8ZPX7cdZMr5EZ93cx8u7lmB3Ie2'
        #}
        
        # Placeholder init
        self._classifier_pool : None | List[AbstractClassifier] = None
        
        self.metavoters = {
            'KNORA-E' : None,
            'KNORA-U' : None,
            'KNORA-BI' : None,
            'META-DES' : None
        }
        
        self.faiss_index = None
        
        self.anomaly_detector = None
        
        self.bert = None
        
        self.X_dsel = None
        self.X_dsel_sbert = None
        self.y_dsel = None
        
        self.metades_classifier = None
        
        return super()._init_hook(*args, **kwargs)
    
    def _load_albert(self):
        try:
            clf = BERT().load()
            self.bert = clf
        except ImportError as e:
            Log().warning(f"BERT dependencies not available: {e}. Skipping ALBERT classifier.", self)
        except Exception as e:
            Log().warning(f"Failed to load ALBERT classifier: {e}. Skipping ALBERT.", self)
            
    def _get_albert(self) -> AbstractClassifier:
        if self.bert is None:
            self._load_albert()
        return self.bert # type: ignore
            
    class EnsembleWrapper:
        def __init__(self, wrapped_ensemble, anomaly_detector=None):
            self.wrapped_ensemble = wrapped_ensemble
            self.anomaly_detector = anomaly_detector
            self.albert = DESFactory()._get_albert() if anomaly_detector else None
            Log().debug(f"Finished {wrapped_ensemble.__class__.__name__} wrapper setup", self)

        def predict(self, X, X_sbert=None) -> np.ndarray:
            if X_sbert is None:
                X_sbert = SBertEmbedder().vectorize(X)

            if not self.anomaly_detector:
                return self.wrapped_ensemble.predict(X, X_sbert=X_sbert)

            is_anomaly_flags = [
                self.anomaly_detector.is_anomaly(x_sbert)
                for x_sbert in X_sbert
            ]

            anomaly_indices = [i for i, flag in enumerate(is_anomaly_flags) if flag]
            normal_indices = [i for i in range(len(X)) if i not in anomaly_indices]

            # Split inputs
            X_anomaly = [X[i] for i in anomaly_indices]
            X_normal = [X[i] for i in normal_indices]
            X_sbert_anomaly = [X_sbert[i] for i in anomaly_indices]
            X_sbert_normal = [X_sbert[i] for i in normal_indices]

            preds_anomaly = self.albert.predict(X_anomaly) if X_anomaly else []
            
            # Convert back to numpy arrays so deslib can do its processing correctly
            X_sbert_normal = np.asarray(X_sbert_normal)
            
            preds_normal = self.wrapped_ensemble.predict(X_normal, X_sbert=X_sbert_normal) if X_normal else []

            # Merge in original order
            final_preds = [None] * len(X)
            for idx, pred in zip(anomaly_indices, preds_anomaly):
                final_preds[idx] = pred
            for idx, pred in zip(normal_indices, preds_normal):
                final_preds[idx] = pred

            return np.asarray(final_preds)

        def predict_proba(self, X, X_sbert=None) -> np.ndarray:
            if X_sbert is None:
                X_sbert = SBertEmbedder().vectorize(X)

            if not self.anomaly_detector:
                return self.wrapped_ensemble.predict_proba(X, X_sbert=X_sbert)

            is_anomaly_flags = [
                self.anomaly_detector.is_anomaly(x_sbert)
                for x_sbert in X_sbert
            ]

            anomaly_indices = [i for i, flag in enumerate(is_anomaly_flags) if flag]
            normal_indices = [i for i in range(len(X)) if i not in anomaly_indices]

            # Split inputs
            X_anomaly = [X[i] for i in anomaly_indices]
            X_normal = [X[i] for i in normal_indices]
            X_sbert_anomaly = [X_sbert[i] for i in anomaly_indices]
            X_sbert_normal = [X_sbert[i] for i in normal_indices]

            probas_anomaly = self.albert.predict_proba(X_anomaly) if X_anomaly else []
            
            # Convert back to numpy arrays so deslib can do its processing correctly
            X_sbert_normal = np.asarray(X_sbert_normal)
            
            probas_normal = self.wrapped_ensemble.predict_proba(X_normal, X_sbert=X_sbert_normal) if X_normal else []

            # Merge in original order
            final_probas = [None] * len(X)
            for idx, proba in zip(anomaly_indices, probas_anomaly):
                final_probas[idx] = proba
            for idx, proba in zip(normal_indices, probas_normal):
                final_probas[idx] = proba

            return np.asarray(final_probas)

    
    def _get_faiss_index(self):
        if self.faiss_index is None:
            self.faiss_index = faiss.read_index(PathUtil().get_faiss_index_path())
            Log().debug(f"Loaded FAISS index : {PathUtil().get_faiss_index_path()}", self)
        return self.faiss_index
        
    
    def _load_classifier_pool(self):
        self._classifier_pool = [
            LogisticRegression().load(),
            LightGBM().load(),
            QDA().load(),
            NaiveBayes().load(),
            MLP().load(),
            XGBoost().load(),
            SVM().load(),
            RandomForest().load(),
            ExtraTrees().load(),
            RuleBasedLinkClassifier().load(),
            LSTM().load(),
            RuleBased().load()
        ]
        
    def _get_classifier_pool(self):
        if self._classifier_pool == None:
            self._load_classifier_pool()
        return self._classifier_pool
        
    def _get_metavoter(self, des_type):
        metavoter = self.metavoters[des_type]
        if metavoter is None:
            if des_type == 'KNORA-BI':
                metavoter = MetavoterKNORABI().load()
                self.metavoters[des_type] = metavoter
            elif des_type == 'KNORA-E':
                metavoter = MetavoterKNORAE().load()
                self.metavoters[des_type] = metavoter
            elif des_type == 'KNORA-U':
                metavoter = MetavoterKNORAU().load()
                self.metavoters[des_type] = metavoter
            elif des_type == 'META-DES':
                metavoter = MetavoterMETADES().load()
                self.metavoters[des_type] = metavoter
            Log().debug(f"Loaded {des_type} metavoter")
        return metavoter
    
    def _load_metades_classifier(self):
        with open(PathUtil().get_pickle_file_path("metades_clf"), 'rb') as f:
            clf = cloudpickle.load(f)
        return clf
            
    
    def _get_metades_classifier(self):
        if self.metades_classifier is None:
            self.metades_classifier = self._load_metades_classifier()
        return self.metades_classifier
    
    def _get_dsel_data(self):
        if self.X_dsel is None or self.X_dsel_sbert is None or self.y_dsel is None:
            X, y = DataSplitDatabaseConnection().get_dsel_strings_labels()
            self.X_dsel = X
            self.y_dsel = y
            X, y = DataSplitDatabaseConnection().get_dsel_vectors_labels()
            self.X_dsel_sbert = X
            gc.collect()
        return self.X_dsel, self.X_dsel_sbert, self.y_dsel
        
    def _get_anomaly_detector(self):
        if self.anomaly_detector is None:
            self.anomaly_detector = AnomalyDetector(self._get_faiss_index())
        return self.anomaly_detector
    
        
    def _create_des(self, des_cls:Type[BaseDES], des_type: str, k: int = 3,voting: Literal['weighted', 'majority', 'meta'] = 'weighted', anomaly_detection: bool = False, DFP: bool = False) -> BaseDES:
        mode_deslib = None
        voting_deslib = None
        metavoter = None
        
        # DESLib setup logic
        if voting == 'weighted':
            mode_deslib = 'hybrid'
            voting_deslib = 'soft'
        elif voting == 'majority':
            mode_deslib = 'selection'
            voting_deslib = 'hard'
        elif voting == 'meta':
            mode_deslib = 'selection'
            voting_deslib = 'meta'
            metavoter = self._get_metavoter(des_type)
            
        ensemble = des_cls(
            pool_classifiers=self._get_classifier_pool(), #static
            k=k,
            mode=mode_deslib,
            voting=voting_deslib,
            metavoter=metavoter,
            DFP=DFP,
            knn_classifier="faiss", #static
            faiss_index=self._get_faiss_index() #static
        )
        X, X_sbert, y = self._get_dsel_data()
        ensemble.fit(X=X, X_sbert=X_sbert, y=y)
        
        return ensemble
            
    
    def KNORA_U(self, k=3, voting : Literal['weighted', 'majority', 'meta'] ='weighted', DFP = False, anomaly_detection = False, anomaly_threshold=0.1) -> EnsembleWrapper:
        anomaly_detector = None
        timer = Timer()
        timer.start("KNORA-U creation")
        
        ensemble = self._create_des(des_cls = KNORAU, des_type="KNORA-U", k=k, DFP=DFP, anomaly_detection=anomaly_detection)
        
        if anomaly_detection:
            anomaly_detector = self._get_anomaly_detector()
            anomaly_detector.distance_threshold = anomaly_threshold   
            
        timer.stop()
        
        return DESFactory.EnsembleWrapper(wrapped_ensemble=ensemble, anomaly_detector=anomaly_detector)  # type: ignore
    
    
    def KNORA_BI(self, k=3, voting : Literal['weighted', 'majority', 'meta'] ='weighted', DFP = False, anomaly_detection = False, anomaly_threshold=0.1) -> EnsembleWrapper:
        anomaly_detector = None
        
        timer = Timer()
        timer.start("KNORA-BI creation")
        ensemble = self._create_des(des_cls = KNORABI, des_type="KNORA-BI", k=k, DFP=DFP, anomaly_detection=anomaly_detection)
        
        if anomaly_detection:
            anomaly_detector = self._get_anomaly_detector()
            anomaly_detector.distance_threshold = anomaly_threshold   
            
        timer.stop()
        
        return DESFactory.EnsembleWrapper(wrapped_ensemble=ensemble, anomaly_detector=anomaly_detector)  # type: ignore
    
    def KNORA_E(self, k=3, voting : Literal['weighted', 'majority', 'meta'] ='weighted', DFP = False, anomaly_detection = False, anomaly_threshold=0.1) -> EnsembleWrapper:
        anomaly_detector = None
        
        timer = Timer()
        timer.start("KNORA-E creation")
        ensemble = self._create_des(des_cls = KNORAE, des_type="KNORA-E", k=k, DFP=DFP, anomaly_detection=anomaly_detection)
        
        if anomaly_detection:
            anomaly_detector = self._get_anomaly_detector()
            anomaly_detector.distance_threshold = anomaly_threshold   
            
        timer.stop()
        
        return DESFactory.EnsembleWrapper(wrapped_ensemble=ensemble, anomaly_detector=anomaly_detector)  # type: ignore
    
    
    def META_DES(self, k=3, voting : Literal['weighted', 'majority', 'meta'] ='weighted', DFP = False, anomaly_detection = False, anomaly_threshold=0.1) -> EnsembleWrapper:
        anomaly_detector = None
        
        timer = Timer()
        timer.start("META-DES creation")
        ensemble = self._create_des(des_cls = METADES, des_type="META-DES", k=k, DFP=DFP, anomaly_detection=anomaly_detection)
        
        if anomaly_detection:
            anomaly_detector = self._get_anomaly_detector()
            anomaly_detector.distance_threshold = anomaly_threshold   
            
        timer.stop()
        
        return DESFactory.EnsembleWrapper(wrapped_ensemble=ensemble, anomaly_detector=anomaly_detector)  # type: ignore
        
        
    
    