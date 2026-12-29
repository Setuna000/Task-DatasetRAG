"""
MaterialsRAG_v2: Hierarchical Canonical Literature Knowledge Graph &
Precedent-Grounded Scientific Dataset Recommendation (G5 Final).
"""
from __future__ import annotations

from .config import MaterialsRAGConfig, load_dotenv
from .online.engine import MaterialsRAGEngine

__all__ = ["MaterialsRAGConfig", "MaterialsRAGEngine", "load_dotenv"]
__version__ = "2.0.0"
