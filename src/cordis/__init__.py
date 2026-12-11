"""Proyecto CORDIS: módulos separados, protocolo común."""

import os
from pathlib import Path

# Los cachés de ejecución pertenecen al proyecto, no al perfil global del usuario.
_cache = Path(__file__).resolve().parents[2] / ".cache"
os.environ.setdefault("MPLCONFIGDIR", str(_cache / "matplotlib"))
os.environ.setdefault("HF_HOME", str(_cache / "huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "0.1.0"
