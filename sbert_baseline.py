"""Sentence-BERT (SBERT) baseline for semantic similarity of Steam game descriptions.

Uses a pre-trained sentence-transformers model to encode game descriptions
and retrieve the most semantically similar games via cosine similarity.
"""

import logging
from dataclasses import dataclass

import numpy as np

from benchmark_utils import load_benchmarked_app_ids, print_ranking
from utils import load_game_names, load_raw_data

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = 'all-MiniLM-L6-v2'


@dataclass
class SBERTConfig:
    """Configuration for SBERT-based retrieval."""

    model_name: str = DEFAULT_MODEL_NAME
    num_neighbors: int = 10
    batch_size: int = 32
    normalize_embeddings: bool = True


def load_descriptions() -> tuple[dict[str, str], list[str]]:
    """Load raw game data and return (app_id -> description_text, ordered app_ids)."""
    steam_sentences = load_raw_data()
    descriptions = {
        app_id: data.get('text', '') for app_id, data in steam_sentences.items()
    }
    app_ids = list(steam_sentences.keys())
    return descriptions, app_ids


def encode_descriptions(
    descriptions: dict[str, str],
    app_ids: list[str],
    config: SBERTConfig,
) -> np.ndarray:
    """Encode all game descriptions using SBERT."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.model_name)
    texts = [descriptions[app_id] for app_id in app_ids]

    logger.info('Encoding %d descriptions with %s', len(texts), config.model_name)
    embeddings = model.encode(
        texts,
        batch_size=config.batch_size,
        normalize_embeddings=config.normalize_embeddings,
        show_progress_bar=True,
    )
    return embeddings


def retrieve_similar_games(
    query_app_ids: list[int] | None = None,
    config: SBERTConfig | None = None,
) -> list[list[str]]:
    """Retrieve similar games for each query using SBERT embeddings."""
    if config is None:
        config = SBERTConfig()

    logging.basicConfig(
        format='%(asctime)s : %(levelname)s : %(message)s',
        level=logging.INFO,
    )

    descriptions, app_ids = load_descriptions()
    embeddings = encode_descriptions(descriptions, app_ids, config)

    game_names, _ = load_game_names(include_genres=False, include_categories=False)

    if query_app_ids is None:
        query_app_ids = load_benchmarked_app_ids(append_hard_coded_app_ids=True)

    app_id_to_idx = {app_id: i for i, app_id in enumerate(app_ids)}
    embedding_norms = np.linalg.norm(embeddings, axis=1)
    matches_as_app_ids = []

    for query_count, query_app_id in enumerate(query_app_ids):
        str_id = str(query_app_id)
        if str_id not in app_id_to_idx:
            logger.warning('Query appID %s not found in dataset', query_app_id)
            matches_as_app_ids.append([])
            continue

        query_idx = app_id_to_idx[str_id]
        query_emb = embeddings[query_idx]

        dot_products = embeddings @ query_emb
        denominators = embedding_norms * np.linalg.norm(query_emb)
        similarities = np.divide(
            dot_products,
            denominators,
            out=np.zeros_like(dot_products, dtype=np.float64),
            where=denominators > 0,
        )

        ranked_indices = np.argsort(similarities)[::-1]
        ranked_indices = ranked_indices[ranked_indices != query_idx]
        top_indices = ranked_indices[: config.num_neighbors]
        similar_app_ids = [app_ids[i] for i in top_indices]

        logger.info(
            '[%d/%d] Query: %s (%s)',
            query_count + 1,
            len(query_app_ids),
            query_app_id,
            game_names.get(str_id, 'Unknown'),
        )

        matches_as_app_ids.append(similar_app_ids)

    print_ranking(query_app_ids, matches_as_app_ids, only_print_banners=True)
    return matches_as_app_ids


if __name__ == '__main__':
    retrieve_similar_games()
