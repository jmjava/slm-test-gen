"""Score one domain assembled from one graph per source.

One invocation is one domain. Pass every source graph for that domain and no
graphs from another domain. Each graph.json is one source. Files stay tied to
that source, so the same relative path in two sources is two files. External
nodes, such as JDK imports, are dropped. A call counts only when its edge is
extracted, or when the graph recorded no confidence. Inferred calls do not
count. Test files do not count. A concept's score is the number of distinct
project files that call it from outside its package. Same-package calls are
framework-internal. implements and inherits are extension, not usage. A path's
score is the number of distinct project files that start that call path by
leaving their own package.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

# One outside caller is a single use. Repeated use starts at the second file.
REPEATED_USE = 2


def load_graph(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list):
        raise ValueError(f"{path} is not a graphify graph.json")
    if not isinstance(payload.get("edges"), list):
        raise ValueError(f"{path} has no edges list")
    return payload


def analyze_graphs(
    graphs: list[tuple[str, dict]],
    *,
    hops: int = 2,
    top: int | None = None,
    sources: Path | None = None,
) -> dict:
    if hops < 1 or hops > 3:
        raise ValueError("--hops must be an integer from 1 to 3")
    if top is not None and top < 1:
        raise ValueError("--top must be positive")
    if not graphs:
        raise ValueError("at least one graph is required")
    ambiguous: list[dict] = []
    nodes, call_edges, method_edges, extend_edges = _merge(graphs, sources, ambiguous)
    used_by: dict[str, set[str]] = defaultdict(set)
    internal_by: dict[str, set[str]] = defaultdict(set)
    extended_by: dict[str, set[str]] = defaultdict(set)
    outgoing: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for source, target, file in call_edges:
        outgoing[source].append((target, file))
        if not file or target not in nodes:
            continue
        home = _qualify(nodes[target]["source"], nodes[target]["source_file"], sources, ambiguous)
        if _package(file) == _package(home):
            internal_by[target].add(file)
        else:
            used_by[target].add(file)
    for owner, method in method_edges:
        used_by[owner] |= used_by[method]
        internal_by[owner] |= internal_by[method]
    for _source, target, file in extend_edges:
        if file:
            extended_by[target].add(file)

    concepts = []
    for node_id, files in used_by.items():
        if not files or node_id not in nodes:
            continue
        node = nodes[node_id]
        concepts.append(
            {
                "id": node_id,
                "label": node["label"],
                "source": node["source"],
                "graph": node["graph"],
                "source_file": node["source_file"],
                "source_location": node["source_location"],
                "score": len(files),
                "internal": len(internal_by.get(node_id) or ()),
                "extended": len(extended_by.get(node_id) or ()),
                "used_by": sorted(files),
            }
        )
    concepts = [concept for concept in concepts if concept["score"] >= REPEATED_USE]
    concepts.sort(key=lambda item: (-item["score"], item["label"], item["source"], item["source_file"], item["id"]))
    if sources is not None:
        from slm_test_gen.syntax import parses_on_its_own

        concepts = [concept for concept in concepts if parses_on_its_own(sources, concept)]
    paths = [path for path in _paths(nodes, outgoing, hops, sources, ambiguous) if path["score"] >= REPEATED_USE]
    paths.sort(key=lambda item: (-item["score"], item["labels"], item["ids"]))
    weights = _file_weights(concepts)
    return {
        "graphs": [name for name, _graph in graphs],
        "score": "distinct project files that call this concept from outside its package on an extracted call, kept when at least two files do so; same-package calls, test files, inferred calls, and implements or inherits do not count",
        "path_score": "distinct project files that start this call path from outside the callee's package, kept when at least two files do so",
        "weight": "highest concept score defined in the file; the training row records this weight and is written once",
        "repeated_use": REPEATED_USE,
        "concepts": concepts if top is None else concepts[:top],
        "paths": paths if top is None else paths[:top],
        "weights": weights,
        "qualify_ambiguous": ambiguous,
    }


def render_summary(report: dict) -> str:
    """Markdown a person can file with the protocol."""
    lines = [
        "# Usage summary",
        "",
        report.get("score") or "",
        "",
        "One report is one domain. Each graph is one source.",
        "Concept scores stay with the definition in that source.",
        "A score counts callers outside the concept's package. Those are the files that interface with it.",
        "A concept is ranked when at least two of those files call it. One caller is a single use.",
        "The report keeps every concept that meets that bar. The count comes from the graphs.",
        "A call from the same package is internal framework code and stays out of the score.",
        "A test file does not count as a caller.",
        "A call marked inferred does not count. A call with no confidence mark counts.",
        "implements and inherits are extension. They stay out of the score.",
        "Call paths that share the same labels are joined across the sources in this report.",
        "A path counts a starting file only when its first hop leaves that file's package.",
        "Training weight for a file is the highest score of a concept defined in that source and file.",
        "The training row records `weight` and is written once. A file with no scored concept weighs 1.",
        "",
        "## Graphs",
        "",
    ]
    for name in report.get("graphs") or []:
        lines.append(f"- `{name}`")
    lines.extend(
        [
            "",
            "## Concepts",
            "",
            "| Score | Internal | Extended | Concept | Source | Defined in | Used by |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for concept in report.get("concepts") or []:
        lines.append(
            "| {score} | {internal} | {extended} | {label} | `{source}` | `{source_file}` | {used} |".format(
                score=concept["score"],
                internal=concept.get("internal") or 0,
                extended=concept.get("extended") or 0,
                label=_cell(str(concept["label"])),
                source=concept.get("source") or "",
                source_file=concept["source_file"] or "",
                used=_used(concept.get("used_by") or []),
            )
        )
    lines.extend(
        [
            "",
            "## Training weights",
            "",
            "| Weight | Source | File | Concept |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in report.get("weights") or []:
        lines.append(
            "| {weight} | `{source}` | `{source_file}` | {concept} |".format(
                weight=row["weight"],
                source=row.get("source") or "",
                source_file=row["source_file"],
                concept=_cell(str(row["concept"])),
            )
        )
    lines.extend(["", "## Common paths", "", "| Score | Path | Started by |", "| --- | --- | --- |"])
    for path in report.get("paths") or []:
        labels = " -> ".join(_cell(str(label)) for label in path.get("labels") or [])
        lines.append(f"| {path['score']} | {labels} | {_used(path.get('used_by') or [])} |")
    lines.append("")
    return "\n".join(lines)


def _file_weights(concepts: list[dict]) -> list[dict]:
    best: dict[tuple[str, str], tuple[int, str, str]] = {}
    for concept in concepts:
        source = str(concept.get("source") or "")
        file = str(concept.get("source_file") or "")
        if not file:
            continue
        key = (source, file)
        score = int(concept["score"])
        current = best.get(key)
        if current is None or score > current[0]:
            best[key] = (score, str(concept["label"]), str(concept.get("graph") or ""))
    rows = [
        {
            "source": source,
            "graph": graph,
            "source_file": file,
            "weight": score,
            "concept": label,
        }
        for (source, file), (score, label, graph) in best.items()
    ]
    rows.sort(key=lambda item: (-item["weight"], item["source"], item["source_file"]))
    return rows


def _used(files: list[str]) -> str:
    shown = files[:8]
    text = ", ".join(f"`{item}`" for item in shown)
    extra = len(files) - len(shown)
    if extra > 0:
        text = f"{text}, +{extra} more"
    return f"{len(files)} files: {text}" if text else "0 files"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def weight_for(report: dict, cited_file: str) -> int:
    """Return the usage score for a training file. Unknown files weigh 1."""
    cited = _norm(cited_file)
    if not cited:
        return 1
    best = _best_weight(report.get("weights") or [], cited, "weight")
    if best:
        return best
    best = _best_weight(report.get("concepts") or [], cited, "score")
    if best:
        return best
    for path in report.get("paths") or []:
        if any(_same_file(str(used), cited) for used in path.get("used_by") or []):
            best = max(best, int(path.get("score") or 0))
    return best or 1


_EXTENDS = frozenset({"implements", "inherits"})
_SOURCE_ROOTS = (
    "src/main/java/",
    "src/main/kotlin/",
    "src/main/scala/",
    "src/main/python/",
    "src/test/java/",
    "src/test/kotlin/",
    "src/main/",
    "src/test/",
    "src/",
)


def _merge(
    graphs: list[tuple[str, dict]],
    sources: Path | None = None,
    ambiguous: list[dict] | None = None,
) -> tuple[dict[str, dict], list[tuple[str, str, str]], list[tuple[str, str]], list[tuple[str, str, str]]]:
    nodes: dict[str, dict] = {}
    call_edges: list[tuple[str, str, str]] = []
    method_edges: list[tuple[str, str]] = []
    extend_edges: list[tuple[str, str, str]] = []
    names = _source_names([name for name, _graph in graphs])
    for index, (name, graph) in enumerate(graphs):
        origin = names[index]
        local: dict[str, str] = {}
        for node in graph.get("nodes") or []:
            if not isinstance(node, dict) or _external(node):
                continue
            ident = str(node.get("id") or "")
            if not ident:
                continue
            prefixed = f"g{index}:{ident}"
            local[ident] = prefixed
            relative = _norm(str(node.get("source_file") or ""))
            nodes[prefixed] = {
                "label": str(node.get("label") or ident),
                "source": origin,
                "source_file": relative,
                "source_location": str(node.get("source_location") or ""),
                "graph": name,
            }
        for edge in graph.get("edges") or []:
            if not isinstance(edge, dict):
                continue
            source = local.get(str(edge.get("source") or ""))
            target = local.get(str(edge.get("target") or ""))
            if not source or not target or source == target:
                continue
            confidence = str(edge.get("confidence") or "")
            if confidence and confidence != "EXTRACTED":
                continue
            relation = str(edge.get("relation") or "")
            relative = _norm(str(edge.get("source_file") or "")) or nodes[source]["source_file"]
            qualified = _qualify(origin, relative, sources, ambiguous)
            if _is_test(qualified):
                continue
            if relation == "calls":
                call_edges.append((source, target, qualified))
            elif relation == "method":
                method_edges.append((source, target))
            elif relation in _EXTENDS:
                extend_edges.append((source, target, qualified))
    return nodes, call_edges, method_edges, extend_edges


def _paths(
    nodes: dict[str, dict],
    outgoing: dict[str, list[tuple[str, str]]],
    hops: int,
    sources: Path | None = None,
    ambiguous: list[dict] | None = None,
) -> list[dict]:
    grouped: dict[tuple[str, ...], set[str]] = {}
    examples: dict[tuple[str, ...], tuple[str, ...]] = {}

    def label(node_id: str) -> str:
        return nodes[node_id]["label"]

    def walk(node_id: str, labels: tuple[str, ...], ids: tuple[str, ...], first_file: str, seen: set[str], left: int) -> None:
        if left == 0:
            return
        for callee, file in outgoing.get(node_id, []):
            if callee in seen:
                continue
            start = first_file
            if not start and file and _crosses(file, nodes.get(callee), sources, ambiguous):
                start = file
            key = labels + (label(callee),)
            ident = ids + (callee,)
            if start:
                grouped.setdefault(key, set()).add(start)
                examples.setdefault(key, ident)
            walk(callee, key, ident, start, seen | {callee}, left - 1)

    for node_id in nodes:
        walk(node_id, (label(node_id),), (node_id,), "", {node_id}, hops)
    rows = []
    for key, files in grouped.items():
        rows.append(
            {
                "labels": list(key),
                "ids": list(examples[key]),
                "score": len(files),
                "used_by": sorted(files),
            }
        )
    return rows


def _best_weight(rows: list[dict], cited: str, field: str) -> int:
    sources = {str(row.get("source") or "") for row in rows if row.get("source")}
    exact = []
    for row in rows:
        qualified = _qualify(str(row.get("source") or ""), str(row.get("source_file") or ""))
        if qualified and (cited == qualified or cited.endswith("/" + qualified)):
            exact.append(row)
    if exact:
        return max(int(row.get(field) or 0) for row in exact)
    head, separator, tail = cited.partition("/")
    scoped = rows
    target = cited
    if separator and head in sources:
        scoped = [row for row in rows if row.get("source") == head]
        target = tail
    best = 0
    for row in scoped:
        if _same_file(str(row.get("source_file") or ""), target):
            best = max(best, int(row.get(field) or 0))
    return best


def _source_names(graph_paths: list[str]) -> list[str]:
    bases = [_source_name(path) for path in graph_paths]
    totals: dict[str, int] = {}
    for base in bases:
        totals[base] = totals.get(base, 0) + 1
    seen: dict[str, int] = {}
    names: list[str] = []
    for base in bases:
        if totals[base] == 1:
            names.append(base)
            continue
        seen[base] = seen.get(base, 0) + 1
        names.append(f"{base}-{seen[base]}")
    return names


def _source_name(graph_path: str) -> str:
    path = Path(graph_path)
    if path.name == "graph.json" and path.parent.name == "graphify-out":
        label = path.parent.parent.name
    else:
        label = path.parent.name or path.stem
    label = label.strip() or "source"
    return label.replace("\\", "/").replace("/", "-")


def _package(qualified: str) -> tuple[str, str]:
    """Source plus the directory that holds the file, after a conventional source root.

    The root may sit behind a module directory. ``module/src/main/kotlin/com/example``
    and ``module/src/test/kotlin/com/example`` are the same package.
    """
    qualified = _norm(qualified)
    source, separator, relative = qualified.partition("/")
    if not separator:
        relative = source
        source = ""
    relative = _strip_source_root(relative)
    parent = Path(relative).parent.as_posix()
    if parent == ".":
        parent = ""
    return source, parent


def _strip_source_root(relative: str) -> str:
    """Drop the longest conventional source root at the leftmost match."""
    best: tuple[int, str] | None = None
    for root in _SOURCE_ROOTS:
        start = 0
        while True:
            index = relative.find(root, start)
            if index < 0:
                break
            if index == 0 or relative[index - 1] == "/":
                if best is None or index < best[0] or (index == best[0] and len(root) > len(best[1])):
                    best = (index, root)
                break
            start = index + 1
    if best is None:
        return relative
    return relative[best[0] + len(best[1]) :]


def _is_test(path: str) -> bool:
    """True for a test source file. Those callers are not practitioner use.

    ``test/`` counts when it is a top-level directory of the repository or of a
    module, including a checkout path such as ``.../drivine/test/``. A package
    directory named test inside ``src/main`` stays production.
    """
    norm = _norm(path)
    if not norm:
        return False
    folded = norm.lower()
    markers = (
        "src/test/",
        "src/commontest/",
        "src/androidtest/",
        "src/jvmtest/",
        "src/jstest/",
        "src/iostest/",
        "src/integrationtest/",
        "src/testfixtures/",
        "src/it/",
        "tests/",
        "__tests__/",
    )
    padded = f"/{folded}"
    if any(f"/{marker}" in padded or folded.startswith(marker) for marker in markers):
        return True
    if _module_test_dir(folded):
        return True
    name = Path(norm).name
    if name.endswith((
        "Test.java",
        "Test.kt",
        "Test.kts",
        "Tests.java",
        "Tests.kt",
        "IT.java",
        "IT.kt",
        "ITCase.java",
    )):
        return True
    folded_name = name.lower()
    if folded_name.endswith((
        ".spec.ts",
        ".test.ts",
        ".spec.tsx",
        ".test.tsx",
        ".spec.js",
        ".test.js",
    )):
        return True
    if folded_name.startswith("test_") and folded_name.endswith(".py"):
        return True
    return folded_name.endswith("_test.py")


def _module_test_dir(folded: str) -> bool:
    """True when a ``test`` directory is the repo root or a module root.

    ``src/main/java/com/example/test/`` is a package. The ``test`` segment there
    sits inside ``src/main`` and does not count.
    """
    parts = [part for part in folded.split("/") if part]
    for index, part in enumerate(parts[:-1]):
        if part != "test":
            continue
        prior = "/".join(parts[:index])
        padded = f"/{prior}/" if prior else "/"
        if "/src/main/" in padded:
            continue
        return True
    return False


def _crosses(
    caller: str,
    callee: dict | None,
    sources: Path | None = None,
    ambiguous: list[dict] | None = None,
) -> bool:
    if not callee:
        return False
    home = _qualify(str(callee.get("source") or ""), str(callee.get("source_file") or ""), sources, ambiguous)
    if not home:
        return False
    return _package(caller) != _package(home)


def _qualify(
    source: str,
    relative: str,
    sources: Path | None = None,
    ambiguous: list[dict] | None = None,
) -> str:
    relative = _norm(relative)
    if not relative:
        return ""
    if not source:
        return relative
    prefix = source + "/"
    if relative == source:
        return relative
    if relative.startswith(prefix):
        rest = relative[len(prefix) :]
        # A module directory can share the repository name. dice/src/... is
        # that module, and the checkout path is dice/dice/src/... A path that
        # is already dice/dice/src/... or dice/build-support/src/... stays.
        # When a checkout is supplied, keep the candidate that exists:
        # repo/relative, or repo/repo/relative. If both or neither exist, keep
        # this rule and record the path.
        if any(rest.startswith(root) for root in _SOURCE_ROOTS):
            doubled = prefix + relative
            if sources is None:
                return doubled
            single_exists = (sources / relative).is_file()
            doubled_exists = (sources / doubled).is_file()
            if single_exists and not doubled_exists:
                return relative
            if doubled_exists and not single_exists:
                return doubled
            _record_ambiguous(
                ambiguous,
                source,
                relative,
                doubled,
                "both" if single_exists else "neither",
            )
            return doubled
        return relative
    return prefix + relative


def _record_ambiguous(
    ambiguous: list[dict] | None,
    source: str,
    relative: str,
    doubled: str,
    reason: str,
) -> None:
    if ambiguous is None:
        return
    for item in ambiguous:
        if item.get("source") == source and item.get("relative") == relative:
            return
    ambiguous.append(
        {
            "source": source,
            "relative": relative,
            "chosen": doubled,
            "candidates": [relative, doubled],
            "reason": reason,
        }
    )


def plan_cases(concepts: list[dict], *, cases: int, concept_count: int | None = None) -> dict:
    """Split a case budget across the top concepts by usage score.

    A concept used by more project files receives more examples. One concept
    may receive 75 and another 110. The example counts sum to ``cases``.
    Examples are the files that use the concept. A concept with fewer call
    sites than its quota keeps every call site it has.
    """
    if cases < 1:
        raise ValueError("--cases must be positive")
    if concept_count is not None and concept_count < 1:
        raise ValueError("--concepts must be positive")
    chosen = [concept for concept in concepts if isinstance(concept, dict)]
    if concept_count is not None:
        chosen = chosen[:concept_count]
    if not chosen:
        raise ValueError("usage report has no concepts")
    scores = [max(0, int(concept.get("score") or 0)) for concept in chosen]
    quotas = _quotas(scores, cases)
    rows = []
    assigned_total = 0
    for concept, score, quota in zip(chosen, scores, quotas):
        files = [str(item) for item in concept.get("used_by") or []]
        taken = files[:quota]
        rows.append(
            {
                "label": concept.get("label"),
                "source": concept.get("source"),
                "source_file": concept.get("source_file"),
                "score": score,
                "examples": quota,
                "available": len(files),
                "assigned": len(taken),
                "files": taken,
            }
        )
        assigned_total += len(taken)
    return {
        "cases": cases,
        "concepts": len(chosen),
        "weight": "usage score; a higher score receives more of the case budget",
        "assigned": assigned_total,
        "rows": rows,
    }


def _quotas(scores: list[int], cases: int) -> list[int]:
    total = sum(scores)
    if total <= 0:
        raise ValueError("concepts have no usage score")
    quotas = [(cases * score) // total for score in scores]
    remainders = [(cases * score) % total for score in scores]
    leftover = cases - sum(quotas)
    order = sorted(range(len(scores)), key=lambda index: (-remainders[index], -scores[index], index))
    for index in order[:leftover]:
        quotas[index] += 1
    return quotas


def render_case_plan(plan: dict) -> str:
    """Markdown breakdown of examples per concept."""
    lines = [
        "# Test case plan",
        "",
        f"{plan['cases']} test cases across {plan['concepts']} concepts.",
        "Each concept's examples follow its usage score.",
        f"{plan['assigned']} examples name a file that uses the concept.",
    ]
    lines.extend(
        [
            "",
            "| Examples | Available | Assigned | Concept | Source |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in plan["rows"]:
        lines.append(
            f"| {row['examples']} | {row['available']} | {row['assigned']} | {_cell(str(row['label']))} | `{row['source']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _external(node: dict) -> bool:
    return node.get("external") is True or node.get("type") == "external"


def _norm(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _same_file(left: str, right: str) -> bool:
    left = _norm(left)
    right = _norm(right)
    if not left or not right:
        return False
    return left == right or left.endswith("/" + right) or right.endswith("/" + left)
