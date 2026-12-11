"""Preprocesamiento explícito para TF-IDF/Word2Vec. NO se usa para Transformers."""
import re
import zlib

from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STEMMER = SnowballStemmer("english")
TOKEN = re.compile(r"[a-z]+")


def tokens(text):
    """Minúsculas, palabras alfabéticas >2 caracteres, stopwords inglesas y stemming.

    Snowball no requiere descargar corpus de NLTK. La lista de stopwords es fija;
    el vocabulario y la poda por frecuencia se estiman solo con entrenamiento.
    """
    return [STEMMER.stem(w) for w in TOKEN.findall(str(text).lower())
            if len(w) > 2 and w not in ENGLISH_STOP_WORDS]


def stable_hash(word):
    return zlib.crc32(word.encode("utf-8"))
