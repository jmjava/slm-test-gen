"""Score one domain assembled from one graph per source.

One invocation is one domain. Pass every source graph for that domain and no
graphs from another domain. Each graph.json is one source. Files stay tied to
that source, so the same relative path in two sources is two files. External
nodes, such as JDK imports, are dropped. A concept's score is the number of
distinct project files that call it or call one of its methods. A path's score
is the number of distinct project files that start that call path.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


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
    top: int = 50,
) -> dict:
    if hops < 1 or hops > 3:
        raise ValueError("--hops must be an integer from 1 to 3")
    if top < 1:
        raise ValueError("--top must be positive")
    if not graphs:
        raise ValueError("at least one graph is required")
    nodes, call_edges, method_edges = _merge(graphs)
    used_by: dict[str, set[str]] = defaultdict(set)
    outgoing: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for source, target, file in call_edges:
        if file:
            used_by[target].add(file)
        outgoing[source].append((target, file))
    for owner, method in method_edges:
        used_by[owner] |= used_by[method]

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
                "used_by": sorted(files),
            }
        )
    concepts.sort(key=lambda item: (-item["score"], item["label"], item["source"], item["source_file"], item["id"]))
    paths = _paths(nodes, outgoing, hops)
    paths.sort(key=lambda item: (-item["score"], item["labels"], item["ids"]))
    weights = _file_weights(concepts)
    return {
        "graphs": [name for name, _graph in graphs],
        "score": "distinct project source files that call this concept, including calls to its methods",
        "path_score": "distinct project source files that start this call path",
        "weight": "highest concept score defined in the file; training repeats a row this many times, capped by --max-repeat",
        "concepts": concepts[:top],
        "paths": paths[:top],
        "weights": weights,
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
        "Call paths that share the same labels are joined across the sources in this report.",
        "Training weight for a file is the highest score of a concept defined in that source and file.",
        "A row is repeated `weight` times, capped by `--max-repeat`. A file with no scored concept weighs 1.",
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
            "| Score | Concept | Source | Defined in | Used by |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for concept in report.get("concepts") or []:
        lines.append(
            "| {score} | {label} | `{source}` | `{source_file}` | {used} |".format(
                score=concept["score"],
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


def _merge(graphs: list[tuple[str, dict]]) -> tuple[dict[str, dict], list[tuple[str, str, str]], list[tuple[str, str]]]:
    nodes: dict[str, dict] = {}
    call_edges: list[tuple[str, str, str]] = []
    method_edges: list[tuple[str, str]] = []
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
            relation = str(edge.get("relation") or "")
            if relation == "calls":
                relative = _norm(str(edge.get("source_file") or "")) or nodes[source]["source_file"]
                call_edges.append((source, target, _qualify(origin, relative)))
            elif relation == "method":
                method_edges.append((source, target))
    return nodes, call_edges, method_edges


def _paths(nodes: dict[str, dict], outgoing: dict[str, list[tuple[str, str]]], hops: int) -> list[dict]:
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
            start = first_file or file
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


def _qualify(source: str, relative: str) -> str:
    relative = _norm(relative)
    if not relative:
        return ""
    if not source:
        return relative
    prefix = source + "/"
    if relative == source or relative.startswith(prefix):
        return relative
    return prefix + relative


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
