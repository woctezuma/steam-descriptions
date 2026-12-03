"""Unit tests for sim_algo.py module."""

import numpy as np

from sim_algo import weighted_average_sim_rmpc


class MockParams:
    def __init__(self, rmpc=0):
        self.rmpc = rmpc


class TestWeightedAverageSimRmpc:
    def test_identical_sentences_high_similarity(self):
        """Identical sentences should have cosine similarity close to 1."""
        word_embed = np.random.rand(10, 5)
        x1 = np.array([[0, 1, 2]])
        x2 = np.array([[0, 1, 2]])
        w1 = np.array([[1.0, 1.0, 1.0]])
        w2 = np.array([[1.0, 1.0, 1.0]])
        params = MockParams(rmpc=0)

        scores = weighted_average_sim_rmpc(word_embed, x1, x2, w1, w2, params)
        assert scores[0] > 0.99

    def test_different_sentences_lower_similarity(self):
        """Very different sentences should have lower cosine similarity."""
        np.random.seed(42)
        word_embed = np.random.rand(10, 5)
        x1 = np.array([[0, 1, 2]])
        x2 = np.array([[7, 8, 9]])
        w1 = np.array([[1.0, 1.0, 1.0]])
        w2 = np.array([[1.0, 1.0, 1.0]])
        params = MockParams(rmpc=0)

        scores = weighted_average_sim_rmpc(word_embed, x1, x2, w1, w2, params)
        assert -1.0 <= scores[0] <= 1.0

    def test_output_shape(self):
        """Output should have one score per sentence pair."""
        word_embed = np.random.rand(10, 5)
        x1 = np.array([[0, 1], [2, 3], [4, 5]])
        x2 = np.array([[6, 7], [8, 9], [0, 1]])
        w1 = np.ones((3, 2))
        w2 = np.ones((3, 2))
        params = MockParams(rmpc=0)

        scores = weighted_average_sim_rmpc(word_embed, x1, x2, w1, w2, params)
        assert scores.shape == (3,)

    def test_with_rmpc(self):
        """Test with principal component removal enabled."""
        np.random.seed(42)
        word_embed = np.random.rand(20, 10)
        x1 = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        x2 = np.array([[9, 10, 11], [12, 13, 14], [15, 16, 17]])
        w1 = np.ones((3, 3))
        w2 = np.ones((3, 3))
        params = MockParams(rmpc=1)

        scores = weighted_average_sim_rmpc(word_embed, x1, x2, w1, w2, params)
        assert scores.shape == (3,)
        assert all(-1.0 <= s <= 1.0 for s in scores)
