"""
Task-DatasetRAG: Hierarchical Canonical Literature Knowledge Graph &
Precedent-Grounded Scientific Dataset Recommendation (G5 Final).
"""
from __future__ import annotations

from .config import TaskDatasetRAGConfig, load_dotenv
from .online.engine import TaskDatasetRAGEngine

__all__ = ["TaskDatasetRAGConfig", "TaskDatasetRAGEngine", "load_dotenv"]
__version__ = "2.0.0"
