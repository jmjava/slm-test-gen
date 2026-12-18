"""Collect third-party callers as slm-test-gen training candidates.

Search terms are import-qualified. Search runs through a runner the caller
supplies. Each accepted hit becomes one training candidate directory.
"""

from slm_test_gen.spider.candidates import collect_candidates
from slm_test_gen.spider.search import search_callers, search_query
from slm_test_gen.spider.terms import import_terms, require_search_term

__all__ = [
    "collect_candidates",
    "import_terms",
    "require_search_term",
    "search_callers",
    "search_query",
]
