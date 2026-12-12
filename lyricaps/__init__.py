from .lyricaps import LyricDescriber
from . import TMIDIX

from .nltk_setup import download_nltk_data, check_nltk_data

if not check_nltk_data():
    download_nltk_data()