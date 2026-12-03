"""BM25 baseline for semantic similarity of Steam game descriptions.

Uses BM25Okapi ranking to retrieve the most relevant games
based on keyword matching of tokenized descriptions.
"""

import logging
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from benchmark_utils import load_benchmarked_app_ids, print_ranking
from utils import load_game_names, load_tokens

logger = logging.getLogger(__name__)


@dataclass
class BM25Config:
    """Configuration for BM25-based retrieval."""

    num_neighbors: int = 10


def build_bm25_index(steam_tokens: dict[str, list[str]]) -> tuple[BM25Okapi, list[str]]:
    """Build a BM25 index from tokenized game descriptions."""
    app_ids = list(steam_tokens.keys())
    corpus = [steam_tokens[app_id] for app_id in app_ids]
    bm25 = BM25Okapi(corpus)
    return bm25, app_ids


def retrieve_similar_games(
    query_app_ids: list[int] | None = None,
    config: BM25Config | None = None,
) -> list[list[str]]:
    """Retrieve similar games for each query using BM25 ranking."""
    if config is None:
        config = BM25Config()

    logging.basicConfig(
        format='%(asctime)s : %(levelname)s : %(message)s',
        level=logging.INFO,
    )

    steam_tokens = load_tokens()
    game_names, _ = load_game_names(include_genres=False, include_categories=False)

    bm25, app_ids = build_bm25_index(steam_tokens)

    if query_app_ids is None:
        query_app_ids = load_benchmarked_app_ids(append_hard_coded_app_ids=True)

    matches_as_app_ids = []

    for query_count, query_app_id in enumerate(query_app_ids):
        str_id = str(query_app_id)
        if str_id not in steam_tokens:
            logger.warning('Query appID %s not found in tokens', query_app_id)
            matches_as_app_ids.append([])
            continue

        query_tokens = steam_tokens[str_id]
        scores = bm25.get_scores(query_tokens)

        ranked = sorted(
            zip(app_ids, scores, strict=False),
            key=lambda x: x[1],
            reverse=True,
        )

        similar = [
            app_id for app_id, score in ranked if app_id != str_id and score > 0
        ][: config.num_neighbors]

        logger.info(
            '[%d/%d] Query: %s (%s)',
            query_count + 1,
            len(query_app_ids),
            query_app_id,
            game_names.get(str_id, 'Unknown'),
        )

        matches_as_app_ids.append(similar)

    print_ranking(query_app_ids, matches_as_app_ids, only_print_banners=True)
    return matches_as_app_ids


if __name__ == '__main__':
    retrieve_similar_games()
