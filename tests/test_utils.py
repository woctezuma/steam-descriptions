"""Unit tests for utils.py module."""

from unittest.mock import mock_open, patch

from utils import (
    compute_tokens,
    get_data_folder,
    get_doc_model_file_name,
    get_raw_data_file_name,
    get_token_file_name,
    get_word_model_file_name,
    load_game_names,
    load_raw_data,
)


class TestPathFunctions:
    def test_get_data_folder(self):
        assert get_data_folder() == 'data/'

    def test_get_raw_data_file_name(self):
        assert get_raw_data_file_name() == 'data/aggregate_prettyprint.json'

    def test_get_token_file_name(self):
        assert get_token_file_name() == 'data/tokens.json'

    def test_get_word_model_file_name(self):
        assert get_word_model_file_name() == 'data/word2vec.model'

    def test_get_doc_model_file_name(self):
        assert get_doc_model_file_name() == 'data/doc2vec.model'


class TestLoadRawData:
    @patch('builtins.open', new_callable=mock_open)
    @patch('json.load')
    def test_load_raw_data_returns_dict(self, mock_json_load, mock_file):
        mock_json_load.return_value = {'10': {'name': 'Counter-Strike', 'text': 'test'}}
        result = load_raw_data()
        assert result == {'10': {'name': 'Counter-Strike', 'text': 'test'}}
        mock_file.assert_called_once_with('data/aggregate_prettyprint.json')

    @patch('builtins.open', new_callable=mock_open)
    @patch('json.load')
    def test_load_raw_data_verbose(self, mock_json_load, mock_file, capsys):
        mock_json_load.return_value = {}
        load_raw_data(verbose=True)
        captured = capsys.readouterr()
        assert 'Loading raw data' in captured.out


class TestLoadGameNames:
    @patch('utils.load_raw_data')
    def test_load_game_names_with_genres_and_categories(self, mock_load):
        mock_load.return_value = {
            '10': {
                'name': 'Counter-Strike',
                'genres': ['Action'],
                'categories': ['Multi-player'],
            },
            '20': {'name': 'Team Fortress', 'genres': ['Action']},
        }
        names, tags = load_game_names(include_genres=True, include_categories=True)
        assert names == {'10': 'Counter-Strike', '20': 'Team Fortress'}
        assert tags['10'] == ['Action', 'Multi-player']
        assert tags['20'] == ['Action']

    @patch('utils.load_raw_data')
    def test_load_game_names_without_tags(self, mock_load):
        mock_load.return_value = {
            '10': {'name': 'Counter-Strike', 'genres': ['Action']},
        }
        names, tags = load_game_names(include_genres=False, include_categories=False)
        assert names == {'10': 'Counter-Strike'}
        assert tags == {'10': []}

    @patch('utils.load_raw_data')
    def test_load_game_names_handles_missing_keys(self, mock_load):
        mock_load.return_value = {
            '10': {'name': 'Game Without Tags'},
        }
        names, tags = load_game_names(include_genres=True, include_categories=True)
        assert names == {'10': 'Game Without Tags'}
        assert tags == {'10': []}


class TestComputeTokens:
    @patch('utils.load_raw_data')
    @patch('utils._load_spacy_model')
    def test_compute_tokens_basic(self, mock_load_model, mock_load_raw):
        from unittest.mock import MagicMock

        mock_load_raw.return_value = {
            '10': {'name': 'Test Game', 'text': 'A great action game'},
        }

        mock_token = MagicMock()
        mock_token.lemma_ = 'game'
        mock_token.is_alpha = True
        mock_token.is_stop = False

        mock_doc = MagicMock()
        mock_doc.__iter__ = lambda self: iter([mock_token, mock_token])
        mock_doc.ents = []

        mock_nlp = MagicMock()
        mock_nlp.return_value = mock_doc
        mock_load_model.return_value = mock_nlp

        result = compute_tokens(use_spacy=True)
        assert '10' in result
        assert isinstance(result['10'], list)

    @patch('utils.load_raw_data')
    def test_compute_tokens_without_spacy(self, mock_load_raw):
        mock_load_raw.return_value = {
            '10': {'name': 'Test Game', 'text': 'a great action game with excitement'},
        }
        result = compute_tokens(use_spacy=False)
        assert '10' in result
        assert len(result['10']) > 0

    @patch('utils.load_raw_data')
    @patch('builtins.open', new_callable=mock_open)
    @patch('json.dump')
    def test_compute_tokens_save_to_disk(
        self, mock_json_dump, mock_file, mock_load_raw
    ):
        mock_load_raw.return_value = {
            '10': {'name': 'Test', 'text': 'some text here for testing'},
        }
        compute_tokens(save_to_disk=True, use_spacy=False)
        mock_json_dump.assert_called_once()
