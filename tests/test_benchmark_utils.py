"""Unit tests for benchmark_utils.py module."""

from unittest.mock import patch

from benchmark_utils import (
    get_app_name,
    get_banner_url,
    get_store_url,
    load_benchmarked_app_ids,
)


class TestUrlFunctions:
    def test_get_store_url(self):
        assert get_store_url(620) == 'https://store.steampowered.com/app/620'
        assert get_store_url(10) == 'https://store.steampowered.com/app/10'

    def test_get_banner_url(self):
        url = get_banner_url(620)
        assert url == 'https://steamcdn-a.akamaihd.net/steam/apps/620/header.jpg'


class TestGetAppName:
    @patch('benchmark_utils.load_game_names')
    def test_get_app_name_known_id(self, mock_load_names):
        mock_load_names.return_value = ({'620': 'Portal 2'}, {})
        assert get_app_name(620) == 'Portal 2'

    @patch('benchmark_utils.load_game_names')
    def test_get_app_name_unknown_id(self, mock_load_names):
        mock_load_names.return_value = ({'620': 'Portal 2'}, {})
        assert get_app_name(999999) == 'Unknown'

    def test_get_app_name_with_provided_names(self):
        names = {'10': 'Counter-Strike'}
        assert get_app_name(10, game_names=names) == 'Counter-Strike'


class TestLoadBenchmarkedAppIds:
    @patch('benchmark_utils.get_top_100_app_ids')
    def test_includes_hard_coded_ids(self, mock_top_100):
        mock_top_100.return_value = [100, 200, 300]
        result = load_benchmarked_app_ids(append_hard_coded_app_ids=True)
        assert 620 in result
        assert 100 in result

    @patch('benchmark_utils.get_top_100_app_ids')
    def test_excludes_removed_ids(self, mock_top_100):
        mock_top_100.return_value = [100, 323370, 200]
        result = load_benchmarked_app_ids(append_hard_coded_app_ids=True)
        assert 323370 not in result

    @patch('benchmark_utils.get_top_100_app_ids')
    def test_without_hard_coded(self, mock_top_100):
        mock_top_100.return_value = [100, 200]
        result = load_benchmarked_app_ids(append_hard_coded_app_ids=False)
        assert 620 not in result
        assert 100 in result
