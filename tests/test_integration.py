"""Integration tests for the Tf-Idf similarity pipeline."""

from unittest.mock import patch

import pytest

from utils import load_game_names


@pytest.fixture
def sample_steam_data():
    """Small fixture dataset mimicking the real data structure."""
    return {
        '10': {
            'name': 'Action Game',
            'text': 'An exciting action game with fast combat and explosions',
            'genres': ['Action'],
            'categories': ['Single-player'],
        },
        '20': {
            'name': 'RPG Game',
            'text': 'A role playing game with quests and character progression',
            'genres': ['RPG'],
            'categories': ['Single-player'],
        },
        '30': {
            'name': 'Strategy Game',
            'text': 'A strategic game requiring planning and tactical thinking',
            'genres': ['Strategy'],
            'categories': ['Multi-player'],
        },
    }


class TestDataLoading:
    @patch('utils.load_raw_data')
    def test_game_names_extraction(self, mock_load, sample_steam_data):
        mock_load.return_value = sample_steam_data
        names, tags = load_game_names()
        assert len(names) == 3
        assert names['10'] == 'Action Game'
        assert 'Action' in tags['10']


class TestTfidfPipeline:
    """Test that Tf-Idf can be trained on a small corpus and produce similarities."""

    def test_tfidf_similarity_basic(self, sample_steam_data):
        from gensim.corpora import Dictionary
        from gensim.models import TfidfModel
        from gensim.similarities import MatrixSimilarity

        documents = [doc['text'].lower().split() for doc in sample_steam_data.values()]

        dct = Dictionary(documents)
        corpus = [dct.doc2bow(doc) for doc in documents]

        tfidf = TfidfModel(corpus)
        tfidf_corpus = tfidf[corpus]

        index = MatrixSimilarity(tfidf_corpus, num_features=len(dct))

        query_bow = dct.doc2bow(documents[0])
        query_tfidf = tfidf[query_bow]
        sims = index[query_tfidf]

        assert len(sims) == 3
        assert sims[0] > sims[1] or sims[0] > sims[2]

    def test_bm25_ranking(self, sample_steam_data):
        """Test BM25 ranking on sample data."""
        from rank_bm25 import BM25Okapi

        corpus = [doc['text'].lower().split() for doc in sample_steam_data.values()]
        bm25 = BM25Okapi(corpus)

        query = 'action combat game'.split()
        scores = bm25.get_scores(query)

        assert len(scores) == 3
        assert scores[0] > scores[1]
        assert scores[0] > scores[2]


class TestSBERTEmbedding:
    """Test SBERT model loading and encoding (skipped if model not available)."""

    def test_sbert_encode(self):
        pytest.importorskip('sentence_transformers')
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(['a great game', 'an exciting adventure'])
        assert embeddings.shape[0] == 2
        assert embeddings.shape[1] == 384
