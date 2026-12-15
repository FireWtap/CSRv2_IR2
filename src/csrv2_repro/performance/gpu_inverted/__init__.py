"""Shared document-only postings and query packing; custom scoring lives in blocked."""

from .index import Index, Queries, build_index, prepare_queries

__all__ = ["Index", "Queries", "build_index", "prepare_queries"]
