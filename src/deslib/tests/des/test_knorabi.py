import numpy as np
import pytest
from sklearn.linear_model import Perceptron
from sklearn.utils.estimator_checks import check_estimator

from deslib.des.knora_bi import KNORABI

def test_check_estimator():
    check_estimator(KNORABI())

def test_estimate_competence_batch(example_estimate_competence,
                                   create_pool_classifiers):
    X, y, neighbors, distances, _, _ = example_estimate_competence

    expected = np.array([
        [1., 1., 1.],
        [2., 1., 2.],
        [0., 3., 0.]
    ])

    knora_bi_test = KNORABI(create_pool_classifiers)
    knora_bi_test.fit(X, y)

    competences = knora_bi_test.estimate_competence(neighbors,
                                                    distances=distances)
    assert np.allclose(competences, expected)

@pytest.mark.parametrize('index, expected', [
    (0, [[True, True, True]]),
    (1, [[True, False, True]]),
    (2, [[False, True, False]])
])
def test_select(index, expected, create_pool_classifiers,
                example_estimate_competence):
    X, y, neighbors, distances, _, _ = example_estimate_competence

    knora_bi_test = KNORABI(create_pool_classifiers)
    knora_bi_test.fit(X, y)
    neighbors = neighbors[index, :].reshape(1, -1)
    distances = distances[index, :].reshape(1, -1)
    competences = knora_bi_test.estimate_competence(neighbors,
                                                    distances=distances)
    selected = knora_bi_test.select(competences)

    assert np.array_equal(selected, expected)

def test_select_none_competent():
    knora_bi_test = KNORABI()
    competences = np.zeros(100)
    selected = knora_bi_test.select(competences)
    expected = np.atleast_2d([True] * 100)

    assert np.array_equal(expected, selected)

def test_predict_proba(create_X_y):
    X, y = create_X_y

    clf1 = Perceptron()
    clf1.fit(X, y)
    KNORABI([clf1, clf1]).fit(X, y)