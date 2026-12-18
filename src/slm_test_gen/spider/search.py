"""Search for callers through a runner the caller supplies.

The runner receives one query string. This module does not start a process
and does not call GitHub itself.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from slm_test_gen.spider.terms import has_forbidden, import_terms, language_qualifier, require_search_term

Runner = Callable[[str], Iterable[object] | None]


def search_query(library: object, language: object, repository: object) -> str:
    """Build a query that quotes each import term and excludes one repository."""
    terms = import_terms(library, language)
    for term in terms:
        require_search_term(term)
    repo = _repository(repository)
    quoted = " OR ".join(f'"{term}"' for term in terms)
    return f"{quoted} -repo:{repo} language:{language_qualifier(language)}"


def search_callers(
    library: object,
    language: object,
    repository: object,
    runner: Runner,
) -> list[object]:
    """Run one search. Validation finishes before the runner is called."""
    query = search_query(library, language, repository)
    if not callable(runner):
        raise ValueError("runner must be callable")
    found = runner(query)
    if found is None:
        return []
    if isinstance(found, dict):
        return [found]
    return list(found)


def _repository(repository: object) -> str:
    if not isinstance(repository, str):
        raise ValueError("repository must be a string")
    if has_forbidden(repository):
        raise ValueError("repository contains a forbidden character")
    repo = repository.strip()
    owner, slash, name = repo.partition("/")
    if not owner or not slash or not name or "/" in name or " " in repo:
        raise ValueError("repository must be owner/name")
    return repo
