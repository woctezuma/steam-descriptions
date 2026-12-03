"""Load and tokenize Steam game data with spaCy."""

import json
from pathlib import Path

import spacy
from gensim.parsing.preprocessing import remove_stopwords, strip_tags
from gensim.utils import simple_preprocess

DATA_FOLDER = Path('data')


def get_data_folder() -> str:
    return str(DATA_FOLDER) + '/'


def get_raw_data_file_name() -> str:
    return str(DATA_FOLDER / 'aggregate_prettyprint.json')


def get_token_file_name() -> str:
    return str(DATA_FOLDER / 'tokens.json')


def get_word_model_file_name() -> str:
    return str(DATA_FOLDER / 'word2vec.model')


def get_doc_model_file_name() -> str:
    return str(DATA_FOLDER / 'doc2vec.model')


def load_raw_data(verbose: bool = False) -> dict:
    """Load raw Steam game data from JSON file.

    Args:
        verbose: If True, print loading message.

    Returns:
        Dictionary mapping app_id to game data.

    Raises:
        FileNotFoundError: If the data file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    if verbose:
        print('Loading raw data')

    path = get_raw_data_file_name()
    if not Path(path).exists():
        raise FileNotFoundError(
            f'Data file not found: {path}. Please ensure the data folder exists.'
        )

    with open(path) as f:
        steam_sentences = json.load(f)

    if not isinstance(steam_sentences, dict):
        raise ValueError(
            f'Expected dict in {path}, got {type(steam_sentences).__name__}'
        )

    return steam_sentences


def load_game_names(
    include_genres: bool = True,
    include_categories: bool = True,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Load game names and tags from raw data.

    Args:
        include_genres: Whether to include genres in tags.
        include_categories: Whether to include categories in tags.

    Returns:
        Tuple of (game_names, game_tags) where game_names maps app_id to name
        and game_tags maps app_id to list of genre/category tags.
    """
    steam_sentences = load_raw_data()

    game_names: dict[str, str] = {}
    game_tags: dict[str, list[str]] = {}

    for app_id, data in steam_sentences.items():
        if not isinstance(data, dict) or 'name' not in data:
            continue

        game_names[app_id] = data['name']
        game_tags[app_id] = []

        if include_genres and 'genres' in data:
            game_tags[app_id].extend(data['genres'])

        if include_categories and 'categories' in data:
            game_tags[app_id].extend(data['categories'])

    return game_names, game_tags


def load_tokens() -> dict[str, list[str]]:
    """Load pre-computed tokens from disk.

    Returns:
        Dictionary mapping app_id to list of tokens.

    Raises:
        FileNotFoundError: If the tokens file does not exist.
    """
    print('Loading tokens')

    path = get_token_file_name()
    if not Path(path).exists():
        raise FileNotFoundError(
            f'Tokens file not found: {path}. Run compute_tokens() first.'
        )

    with open(path) as f:
        steam_tokens = json.load(f)

    return steam_tokens


def _load_spacy_model(model_name: str = 'en_core_web_lg'):
    """Load a spaCy model with a helpful error message if not installed."""
    try:
        return spacy.load(model_name)
    except OSError as e:
        raise OSError(
            f'spaCy model "{model_name}" not found. '
            f'Install it with: python -m spacy download {model_name}'
        ) from e


def compute_tokens(
    steam_sentences: dict | None = None,
    save_to_disk: bool = False,
    use_spacy: bool = False,
) -> dict[str, list[str]]:
    """Tokenize game descriptions.

    Args:
        steam_sentences: Pre-loaded data, or None to load from disk.
        save_to_disk: Whether to save tokens to disk.
        use_spacy: Whether to use spaCy for tokenization (lemmatization,
            named entity recognition) instead of simple preprocessing.

    Returns:
        Dictionary mapping app_id to list of tokens.
    """
    print('Computing tokens')

    if steam_sentences is None:
        steam_sentences = load_raw_data()

    steam_tokens: dict[str, list[str]] = {}

    if use_spacy:
        nlp = _load_spacy_model('en_core_web_lg')

    counter = 0
    num_games = len(steam_sentences)

    for app_id, game_data in steam_sentences.items():
        if not isinstance(game_data, dict) or 'text' not in game_data:
            steam_tokens[app_id] = []
            continue

        counter += 1

        if (counter % 1000) == 0:
            print(
                f'[{counter}/{num_games}] appID = {app_id} ({game_data.get("name", "Unknown")})',
            )

        if use_spacy:
            original_str = str(strip_tags(game_data['text']))
            original_str = original_str.replace('\t', ' ')
            original_str = original_str.strip().replace('\n', ' ').replace('\r', ' ')
            original_str = (
                original_str.replace('&amp;', 'and')
                .replace('&gt;', '>')
                .replace('&lt;', '<')
            )

            doc = nlp(original_str)
            ents = [str(entity).strip() for entity in doc.ents]

            game_tokens = [
                token.lemma_ for token in doc if token.is_alpha and not token.is_stop
            ]

            relevant_entities = [str(entity) for entity in ents if len(entity) > 1]
            game_tokens.extend(relevant_entities)
        else:
            game_tokens = simple_preprocess(
                remove_stopwords(strip_tags(game_data['text'])),
                deacc=True,
                min_len=3,
            )

        steam_tokens[app_id] = list(game_tokens)

    if save_to_disk:
        with open(get_token_file_name(), 'w') as f:
            json.dump(steam_tokens, f)

    return steam_tokens


if __name__ == '__main__':
    compute_tokens(save_to_disk=True, use_spacy=True)
