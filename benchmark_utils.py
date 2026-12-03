"""Benchmark utilities for loading app IDs and generating URLs."""

import steamspypi

from utils import load_game_names


def get_top_100_app_ids() -> list[int]:
    """Fetch the top 100 Steam app IDs from the last 2 weeks.

    Returns:
        List of integer app IDs.
    """
    data_request = {'request': 'top100in2weeks'}
    data = steamspypi.download(data_request)
    return [int(app_id) for app_id in data]


def load_benchmarked_app_ids(append_hard_coded_app_ids: bool = True) -> list[int]:
    """Load benchmark app IDs (top 100 + hard-coded, minus unavailable).

    Args:
        append_hard_coded_app_ids: Whether to append a curated list of app IDs.

    Returns:
        List of integer app IDs to use as queries.
    """
    top_100_app_ids = get_top_100_app_ids()

    additional_app_ids_as_str = [
        '620',
        '364470',
        '504230',
        '583950',
        '646570',
        '863550',
        '794600',
        '814380',
    ]
    additional_app_ids = [int(app_id) for app_id in additional_app_ids_as_str]

    benchmarked_app_ids = list(top_100_app_ids)
    if append_hard_coded_app_ids:
        for app_id in set(additional_app_ids).difference(top_100_app_ids):
            benchmarked_app_ids.append(app_id)

    removed_app_ids = {323370}
    benchmarked_app_ids = [
        app_id for app_id in benchmarked_app_ids if app_id not in removed_app_ids
    ]

    return benchmarked_app_ids


def get_app_name(
    app_id: int,
    game_names: dict[str, str] | None = None,
) -> str:
    """Get the display name for an app ID.

    Args:
        app_id: Steam app ID.
        game_names: Pre-loaded name mapping, or None to load from disk.

    Returns:
        Game name or 'Unknown' if not found.
    """
    if game_names is None:
        game_names, _ = load_game_names(include_genres=False, include_categories=False)

    return game_names.get(str(app_id), 'Unknown')


def get_store_url(app_id: int) -> str:
    """Get the Steam store page URL for an app."""
    return f'https://store.steampowered.com/app/{app_id}'


def get_banner_url(app_id: int) -> str:
    """Get the Steam CDN banner image URL for an app."""
    return f'https://steamcdn-a.akamaihd.net/steam/apps/{app_id}/header.jpg'


def print_ranking(
    query_app_ids: list[int],
    reference_app_id_counters: list[list],
    num_elements_displayed: int = 10,
    only_print_banners: bool = False,
    game_names: dict[str, str] | None = None,
) -> None:
    """Print ranked results for each query as Markdown.

    Args:
        query_app_ids: List of query app IDs.
        reference_app_id_counters: List of ranked app ID lists, one per query.
        num_elements_displayed: Maximum number of results to show per query.
        only_print_banners: If True, print banner image links; else plain text.
        game_names: Pre-loaded name mapping, or None to load from disk.
    """
    if game_names is None:
        game_names, _ = load_game_names(include_genres=False, include_categories=False)

    image_link_str = '[<img alt="{}" src="{}" width="{}">]({})'
    image_width = 150

    for query_counter, query_app_id in enumerate(query_app_ids):
        app_name = get_app_name(query_app_id, game_names=game_names)

        print(
            f'\nQuery appID: {query_app_id} ([{app_name}]({get_store_url(query_app_id)}))\n',
        )

        reference_app_id_counter = reference_app_id_counters[query_counter]

        for rank, app_id in enumerate(reference_app_id_counter):
            name = get_app_name(int(app_id), game_names=game_names)
            if only_print_banners:
                print(
                    image_link_str.format(
                        name,
                        get_banner_url(int(app_id)),
                        image_width,
                        get_store_url(int(app_id)),
                    ),
                )
            else:
                print(
                    f'{rank + 1:2}) app: {app_id} ({name} @ {get_store_url(int(app_id))})',
                )

            if rank >= (num_elements_displayed - 1):
                break


if __name__ == '__main__':
    benchmarked_app_ids = load_benchmarked_app_ids(append_hard_coded_app_ids=True)
    print(benchmarked_app_ids)
