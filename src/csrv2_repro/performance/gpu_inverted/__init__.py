"""Exact GPU inverted lists: document-only setup, explicit query-time accumulation.

Importing this package does not import Triton or replace any PyTorch operator.
"""

from .index import Index, build_index, load_index, prepare_queries, save_index, score

__all__ = ["Index", "build_index", "load_index", "prepare_queries", "save_index", "score"]
