"""Unit tests for the SBERT baseline."""

import sys
from unittest.mock import MagicMock, patch

import numpy as np

from sbert_baseline import SBERTConfig, encode_descriptions, retrieve_similar_games


def _retrieve_with_embeddings(
    embeddings: np.ndarray,
    num_neighbors: int = 2,
) -> list[list[str]]:
    app_ids = [str(index) for index in range(1, len(embeddings) + 1)]
    descriptions = {app_id: '' for app_id in app_ids}

    with (
        patch(
            'sbert_baseline.load_descriptions',
            return_value=(descriptions, app_ids),
        ),
        patch('sbert_baseline.encode_descriptions', return_value=embeddings.copy()),
        patch('sbert_baseline.load_game_names', return_value=({}, {})),
        patch('sbert_baseline.print_ranking'),
    ):
        return retrieve_similar_games(
            [1],
            SBERTConfig(num_neighbors=num_neighbors, normalize_embeddings=False),
        )


def test_retrieval_uses_cosine_similarity_for_unnormalized_embeddings():
    embeddings = np.array([[1.0, 0.0], [10.0, 10.0], [1.0, 0.0]])

    assert _retrieve_with_embeddings(embeddings) == [['3', '2']]


def test_retrieval_excludes_query_when_num_neighbors_exceeds_corpus_size():
    embeddings = np.array([[1.0, 0.0], [10.0, 10.0], [1.0, 0.0]])

    result = _retrieve_with_embeddings(embeddings, num_neighbors=10)

    assert result == [['3', '2']]


def test_retrieval_handles_zero_length_embeddings():
    embeddings = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])

    result = _retrieve_with_embeddings(embeddings)

    assert len(result[0]) == 2
    assert set(result[0]) == {'2', '3'}


def test_encode_descriptions_uses_mocked_model():
    sentence_transformers = MagicMock()
    model = sentence_transformers.SentenceTransformer.return_value
    model.encode.return_value = np.zeros((2, 384))
    descriptions = {'1': 'a great game', '2': 'an exciting adventure'}
    config = SBERTConfig(batch_size=7, normalize_embeddings=False)

    with patch.dict(sys.modules, {'sentence_transformers': sentence_transformers}):
        embeddings = encode_descriptions(descriptions, ['1', '2'], config)

    assert embeddings.shape == (2, 384)
    sentence_transformers.SentenceTransformer.assert_called_once_with(
        config.model_name,
    )
    model.encode.assert_called_once_with(
        ['a great game', 'an exciting adventure'],
        batch_size=7,
        normalize_embeddings=False,
        show_progress_bar=True,
    )
