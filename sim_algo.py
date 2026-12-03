"""Weighted average + principal component removal for sentence similarity.

Code from: Sanjeev Arora, Yingyu Liang, Tengyu Ma,
"A Simple but Tough-to-Beat Baseline for Sentence Embeddings", 2016.
Reference: https://github.com/PrincetonML/SIF
"""

from typing import Protocol

import numpy as np

import SIF_embedding


class SIFParams(Protocol):
    """Protocol for SIF embedding parameters."""

    rmpc: int


def weighted_average_sim_rmpc(
    word_embed: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    params: SIFParams,
) -> np.ndarray:
    """Compute cosine similarity between sentence pairs with SIF embedding.

    Args:
        word_embed: Word embedding matrix where word_embed[i, :] is the vector for word i.
        x1: Word indices for the first sentence in each pair.
        x2: Word indices for the second sentence in each pair.
        w1: Weights for words in the first sentence.
        w2: Weights for words in the second sentence.
        params: Parameters object with rmpc attribute (number of principal components to remove).

    Returns:
        Array of cosine similarity scores, one per sentence pair.
    """
    emb1 = SIF_embedding.sif_embedding(word_embed, x1, w1, params)
    emb2 = SIF_embedding.sif_embedding(word_embed, x2, w2, params)

    inn = (emb1 * emb2).sum(axis=1)
    emb1norm = np.sqrt((emb1 * emb1).sum(axis=1))
    emb2norm = np.sqrt((emb2 * emb2).sum(axis=1))

    denom = emb1norm * emb2norm
    scores = np.where(denom > 0, inn / np.maximum(denom, 1e-10), 0.0)
    return scores
