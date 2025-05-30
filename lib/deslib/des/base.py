from abc import ABCMeta

import numpy as np
from sklearn.base import check_is_fitted
from sklearn.exceptions import NotFittedError

from deslib.base import BaseDS
from deslib.util.aggregation import (aggregate_proba_ensemble_weighted,
                                     sum_votes_per_class,
                                     get_weighted_votes)
from src.util.debug import Log


class BaseDES(BaseDS):
    """Base class for a Dynamic Ensemble Selection (DES).

    All dynamic ensemble selection techniques should inherit from this class.

    Warning: This class should not be instantiated directly, use
    derived classes instead.

    """
    __metaclass__ = ABCMeta

    def __init__(self, pool_classifiers=None, k=7, DFP=False, with_IH=False,
                 safe_k=None, IH_rate=0.30, mode='selection', voting='hard', metavoter=None,
                 needs_proba=False, random_state=None,
                 knn_classifier='knn', knn_metric='minkowski', knne=False,
                 DSEL_perc=0.5, n_jobs=-1, knn_options=None):

        super(BaseDES, self).__init__(pool_classifiers=pool_classifiers,
                                      k=k,
                                      DFP=DFP,
                                      with_IH=with_IH,
                                      safe_k=safe_k,
                                      IH_rate=IH_rate,
                                      needs_proba=needs_proba,
                                      random_state=random_state,
                                      knn_classifier=knn_classifier,
                                      knn_metric=knn_metric,
                                      knne=knne,
                                      DSEL_perc=DSEL_perc, 
                                      n_jobs=n_jobs,
                                      knn_options=knn_options,
                                      voting=voting, metavoter=metavoter)
        self.mode = mode
        

    def classify_with_ds(self, predictions, probabilities=None,
                         competence_region=None, distances=None,
                         DFP_mask=None):
        """Predicts the label of the corresponding query sample.

        If self.mode == "selection", the selected ensemble is combined using
        the majority voting rule

        If self.mode == "weighting", all base classifiers are used for
        classification, however their influence in the final decision are
        weighted according to their estimated competence level. The weighted
        majority voting scheme is used to combine the decisions of the
        base classifiers.

        If self.mode == "hybrid",  A hybrid Dynamic selection and weighting
        approach is used. First an ensemble with the competent base classifiers
        are selected. Then, their decisions are aggregated using the weighted
        majority voting rule according to its competence level estimates.

        Parameters
        ----------
        predictions : array of shape (n_samples, n_classifiers)
                      Predictions of the base classifier for all test examples.

        probabilities : array of shape (n_samples, n_classifiers, n_classes)
            Probabilities estimates of each base classifier for all test
            examples. (For methods that always require probabilities from
            the base classifiers).

        competence_region : array of shape (n_samples, n_neighbors)
            Indices of the k nearest neighbors according for each test sample.

        distances : array of shape (n_samples, n_neighbors)
                        Distances from the k nearest neighbors to the query

        DFP_mask : array of shape (n_samples, n_classifiers)
            Mask containing 1 for the selected base classifier and 0 otherwise.

        Returns
        -------
        predicted_label : array of shape (n_samples)
                          Predicted class label for each test example.
        """
        probas = self.predict_proba_with_ds(predictions, probabilities,
                                            competence_region, distances,
                                            DFP_mask)
        return probas.argmax(axis=1)

    def predict_proba_with_ds(self, predictions, probabilities=None,
                              competence_region=None, distances=None,
                              DFP_mask=None):
        """Predicts the posterior probabilities of the corresponding query.

        If self.mode == "selection", the selected ensemble is used to estimate
        the probabilities. The average rule is used
        to give probabilities estimates.

        If self.mode == "weighting", all base classifiers are used for
        estimating the probabilities, however their influence in the final
        decision are weighted according to their estimated competence level.
        A weighted average method is used to give the probabilities estimates.

        If self.mode == "Hybrid",  A hybrid Dynamic selection and weighting
        approach is used. First an ensemble with the competent base classifiers
        are selected. Then, their decisions are aggregated using a weighted
        average rule to give the probabilities estimates.

        Parameters
        ----------
        predictions : array of shape (n_samples, n_classifiers)
            Predictions of the base classifier for all test examples.

        probabilities : array of shape (n_samples, n_classifiers, n_classes)
            Probabilities estimates of each base classifier for all samples.

        competence_region : array of shape (n_samples, n_neighbors)
            Indices of the k nearest neighbors.
        distances : array of shape (n_samples, n_neighbors)
            Distances from the k nearest neighbors to the query

        DFP_mask : array of shape (n_samples, n_classifiers)
            Mask containing 1 for the selected base classifier and 0 otherwise.

        Returns
        -------
        predicted_proba : array = [n_samples, n_classes]
                          The probability estimates for all test examples.
        """
        if self.needs_proba:
            competences = self.estimate_competence_from_proba(
                neighbors=competence_region,
                distances=distances,
                probabilities=probabilities)
        else:
            competences = self.estimate_competence(
                competence_region=competence_region,
                distances=distances,
                predictions=predictions)
        
        if self.DFP:
            # FIRE-DES pruning.
            competences = competences * DFP_mask

        if self.mode == "selection":
            predicted_proba = self._dynamic_selection(competences,
                                                      predictions,
                                                      probabilities)
        elif self.mode == "weighting":
            predicted_proba = self._dynamic_weighting(competences, predictions,
                                                      probabilities)
        else:
            predicted_proba = self._hybrid(competences, predictions,
                                           probabilities)

        return predicted_proba
    
    def _build_meta_features(self, competences, probabilities, selected_classifiers) -> np.ndarray:
        """
        Combine classifier competencies and predicted probabilities into a single feature vector,
        preserving order and zeroing out unselected classifiers.    
        Parameters:
            competences (np.ndarray): Shape (n_classifiers,) - competence values for each classifier.
            probabilities (np.ndarray): Shape (n_classifiers, n_classes) - predicted class probabilities.
            selected_classifiers (np.ndarray): Shape (n_classifiers,) - boolean mask of selected classifiers.   
        Returns:
            np.ndarray: Flat array with features: [c0, p0_0, p0_1, ..., c1, p1_0, p1_1, ..., ...]
                        If a classifier is unselected, its competence and probs are zeroed.
        """
        n_classifiers, n_classes = probabilities.shape
        features = []   
        for i in range(n_classifiers):
            if selected_classifiers[i]:
                comp = competences[i]
                probas = probabilities[i]
            else:
                comp = 0.0
                probas = np.zeros(n_classes)    
            features.append(comp)
            features.extend(probas) 
        return np.array(features, dtype=np.float32)
    
    def _predict_proba_with_raw_outputs(self, predictions, probabilities=None,competence_region=None, distances=None, DFP_mask=None):
        if self.needs_proba:
            competences = self.estimate_competence_from_proba(
                neighbors=competence_region,
                distances=distances,
                probabilities=probabilities)
        else:
            competences = self.estimate_competence(
                competence_region=competence_region,
                distances=distances,
                predictions=predictions)
        if self.DFP:
            # FIRE-DES pruning.
            competences = competences * DFP_mask

        selected_classifiers = self.select(competences=competences)
        if self.mode == "selection":
            metafeatures = self._build_meta_features(competences=competences, probabilities=probabilities, selected_classifiers=selected_classifiers)
            predicted_proba = self.metavoter.predict_proba(metafeatures)
        elif self.mode == "weighting":
            predicted_proba = self._dynamic_weighting(competences, predictions,
                                                      probabilities)
            
        elif self.mode == "hybrid":
            predicted_proba = self._hybrid(competences, predictions,
                                           probabilities)

        return predicted_proba
            

    def _dynamic_selection(self, competences, predictions, probabilities):
        """ Combine models using dynamic ensemble selection. """
        selected_classifiers = self.select(competences)
        if self.voting == 'hard': # Majority voting
            votes = np.ma.MaskedArray(predictions, ~selected_classifiers)
            votes = sum_votes_per_class(votes, self.n_classes_)
            predicted_proba = votes / votes.sum(axis=1)[:, None]
        elif self.voting == 'soft': 
            masked_proba = self._mask_proba(probabilities,
                                            selected_classifiers)
            predicted_proba = np.mean(masked_proba, axis=1)
        elif self.voting == 'meta':
            metafeatures = self._build_meta_features(competences=competences, probabilities=probabilities, selected_classifiers=selected_classifiers)
            predicted_proba = self.metavoter.predict_proba(metafeatures)
        return predicted_proba

    def _dynamic_weighting(self, competences, predictions, probabilities):
        """ Combine models using dynamic weighting. """
        if self.voting == 'hard':
            w_votes, _ = get_weighted_votes(predictions,
                                            competences,
                                            np.arange(self.n_classes_))
            predicted_proba = w_votes / w_votes.sum(axis=1)[:, None]
        elif self.voting == 'soft':
            predicted_proba = aggregate_proba_ensemble_weighted(
                probabilities, competences)
        elif self.voting == 'meta':

            # Predict classes
            predicted_proba = self.metavoter.predict_proba(per_clf_feats)
            
        return predicted_proba

    def _hybrid(self, competences, predictions, probabilities):
        """ Combine models using a hybrid dynamic selection + weighting. """
        selected_classifiers = self.select(competences)
        if self.voting == 'hard':
            votes = np.ma.MaskedArray(predictions, ~selected_classifiers)
            w_votes, _ = get_weighted_votes(votes, competences,
                                            np.arange(self.n_classes_))
            predicted_proba = w_votes / w_votes.sum(axis=1)[:, None]
        elif self.voting == 'soft':
            masked_proba = self._mask_proba(probabilities,
                                            selected_classifiers)
            predicted_proba = aggregate_proba_ensemble_weighted(
                masked_proba, competences)
        elif self.voting == 'meta':
            
            
            
            self.metavoter.predict()
        return predicted_proba

    @staticmethod
    def _mask_proba(probabilities, selected_classifiers):
        # Broadcast the selected classifiers mask
        # to cover the last axis (n_classes):
        selected_classifiers = np.expand_dims(selected_classifiers,
                                              axis=2)
        selected_classifiers = np.broadcast_to(selected_classifiers,
                                               probabilities.shape)
        masked_proba = np.ma.MaskedArray(probabilities,
                                         ~selected_classifiers)
        return masked_proba

    def _validate_parameters(self):
        super(BaseDES, self)._validate_parameters()

        if not isinstance(self.mode, str):
            raise TypeError(
                'Parameter "mode" should be a string.'
                ' Currently "mode" = {}' .format(type(self.mode)))

        if self.mode not in ['selection', 'hybrid', 'weighting']:
            raise ValueError(
                'Invalid value for parameter "mode".'
                ' "mode" should be one of these options '
                '{selection, hybrid, weighting}')

        if self.voting not in ['soft', 'hard', 'cluster', 'meta']:
            raise ValueError('Invalid value for parameter "voting".'
                             ' "voting" should be one of these options '
                             '{soft, hard, cluster, meta}')
        if self.voting == 'soft':
            self._check_predict_proba()
