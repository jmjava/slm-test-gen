"""Command line for admit, discover, and lora."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from slm_test_gen import __version__
from slm_test_gen.corpus import load_corpus
from slm_test_gen.discover import discover
from slm_test_gen.gate import admit
from slm_test_gen.graphify import FixtureGraphClient, SubprocessGraphClient
from slm_test_gen.lora import export_lora
from slm_test_gen.pack import iter_candidates, list_packs, load_candidate, load_pack
from slm_test_gen.split import build_manifest, exam_texts, render_manifest, write_exam_tasks, write_training_tasks
from slm_test_gen.upstream_behavior import project_check
from slm_test_gen.usage import analyze_graphs, load_graph, plan_cases, render_case_plan, render_summary
from slm_test_gen.versions import GRAPHIFY_COMMIT, GRAPHIFY_PYTHON


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slm-test-gen")
    parser.add_argument("--version", action="version", version=f"slm-test-gen {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    admit_parser = sub.add_parser("admit", help="admit test candidates into a holdout directory")
    _add_pack(admit_parser)
    admit_parser.add_argument("--candidate", action="append", default=[], type=Path)
    admit_parser.add_argument("--candidates", type=Path)
    admit_parser.add_argument("--corpus", required=True, type=Path)
    admit_parser.add_argument("--out", required=True, type=Path)
    admit_parser.add_argument("--records", type=Path)
    _add_threshold(admit_parser)
    admit_parser.add_argument("--allow-empty-corpus", action="store_true")

    discover_parser = sub.add_parser("discover", help="classify Graphify hits into test and training")
    _add_pack(discover_parser)
    discover_parser.add_argument("--source-root", required=True, type=Path)
    discover_parser.add_argument("--train-root", required=True, type=Path)
    discover_parser.add_argument("--out", required=True, type=Path)
    discover_parser.add_argument("--graphify-client", choices=("cli", "python"), default="cli")
    discover_parser.add_argument("--graphify", default="graphify")
    discover_parser.add_argument("--graph-fixture", type=Path)
    discover_parser.add_argument("--budget", type=int, default=2000)
    discover_parser.add_argument("--depth", type=int, default=2)

    lora_parser = sub.add_parser("lora", help="write LoRA rows from the training split")
    _add_pack(lora_parser)
    lora_parser.add_argument("--candidates", required=True, type=Path)
    lora_parser.add_argument("--holdout", required=True, type=Path)
    lora_parser.add_argument("--out", required=True, type=Path)
    lora_parser.add_argument("--format", choices=("instruct", "messages", "both"), default="both")
    _add_threshold(lora_parser)
    lora_parser.add_argument("--allow-empty-holdout", action="store_true")
    lora_parser.add_argument("--usage", type=Path, help="usage report from analyze; weights training rows by source and file")
    lora_parser.add_argument("--max-repeat", type=int, default=8, help="accepted for older commands; a training row is written once")
    lora_parser.add_argument("--exam-manifest", type=Path, help="frozen split; reject training files that near-copy an exam file")
    lora_parser.add_argument("--sources", type=Path, help="checkout root used to read exam files named by the manifest")

    analyze_parser = sub.add_parser("analyze", help="join one graph per source into one domain report")
    analyze_parser.add_argument("--graph", action="append", required=True, type=Path, help="graph.json for one source; repeat for every source in the domain")
    analyze_parser.add_argument("--out", required=True, type=Path)
    analyze_parser.add_argument("--summary", type=Path, help="markdown summary; defaults to the JSON sibling")
    analyze_parser.add_argument("--hops", type=int, default=2, help="call-path length, 1 to 3 (default 2)")
    analyze_parser.add_argument("--top", type=int, help="optional limit on the ranked concepts and paths; omit to keep every item with repeated use")
    analyze_parser.add_argument("--sources", type=Path, help="checkout root; drop a concept whose declaration does not parse on its own")

    split_parser = sub.add_parser("split", help="hold out one example of each concept and keep another for training")
    split_parser.add_argument("--usage", required=True, type=Path)
    split_parser.add_argument("--out", required=True, type=Path)
    split_parser.add_argument("--sources", type=Path, help="checkout root; drop concepts that do not parse, and read exam files")
    split_parser.add_argument("--corpus", type=Path, help="pretraining corpus directory recorded on the manifest")
    split_parser.add_argument("--tasks", type=Path, help="directory for exam candidates")
    split_parser.add_argument("--train-tasks", type=Path, help="directory for training candidates; requires --sources")
    split_parser.add_argument("--domain", default="domain")
    split_parser.add_argument("--max-repeat", type=int, default=8)

    cases_parser = sub.add_parser("cases", help="split a test-case budget across concepts")
    cases_parser.add_argument("--usage", required=True, type=Path, help="usage report from analyze")
    cases_parser.add_argument("--out", required=True, type=Path)
    cases_parser.add_argument("--cases", required=True, type=int, help="number of test cases to allocate")
    cases_parser.add_argument("--concepts", type=int, help="optional limit on how many ranked concepts share the cases; omit to use every concept in the usage report")

    packs_parser = sub.add_parser("packs", help="list domain packs")
    packs_parser.add_argument("--dir", type=Path, default=Path("packs"))

    args = parser.parse_args(argv)
    try:
        if args.command == "admit":
            return _admit(args)
        if args.command == "discover":
            return _discover(args)
        if args.command == "lora":
            return _lora(args)
        if args.command == "analyze":
            return _analyze(args)
        if args.command == "cases":
            return _cases(args)
        if args.command == "split":
            return _split(args)
        return _packs(args)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"slm-test-gen: {exc}", file=sys.stderr)
        return 2


def _add_pack(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pack", required=True, type=Path)


def _add_threshold(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--threshold", type=float, default=0.85)


def _admit(args: argparse.Namespace) -> int:
    _check_threshold(args.threshold)
    pack = load_pack(args.pack)
    directories = _candidate_dirs(args.candidate, args.candidates)
    corpus = load_corpus(args.corpus)
    admitted = 0
    for directory in directories:
        candidate = load_candidate(directory)
        record = admit(
            candidate,
            pack,
            corpus,
            args.out,
            threshold=args.threshold,
            allow_empty_corpus=args.allow_empty_corpus,
            records_dir=args.records,
        )
        if record.admitted:
            admitted += 1
            print(f"admitted {record.task_id} -> {record.output_path}")
        else:
            print(f"rejected {record.task_id}: {'; '.join(record.reasons)}")
    print(f"{admitted}/{len(directories)} admitted")
    return 0 if admitted == len(directories) else 1


def _discover(args: argparse.Namespace) -> int:
    if args.depth < 1 or args.depth > 6:
        raise ValueError("--depth must be an integer from 1 to 6")
    if args.budget < 1:
        raise ValueError("--budget must be positive")
    pack = load_pack(args.pack)
    if args.graph_fixture:
        payload = json.loads(args.graph_fixture.read_text(encoding="utf-8"))
        client = FixtureGraphClient(args.source_root, args.train_root, payload)
        label = "fixture"
    else:
        client = SubprocessGraphClient(args.graphify_client, args.graphify)
        label = args.graphify_client
    report = discover(
        pack,
        args.source_root,
        args.train_root,
        client,
        args.out,
        budget=args.budget,
        depth=args.depth,
        graphify_label=label,
    )
    print(
        f"discover {pack.domain}: {len(report['test'])} test, {len(report['training'])} training"
        f" -> {args.out / 'report.json'}"
    )
    return 0


def _lora(args: argparse.Namespace) -> int:
    _check_threshold(args.threshold)
    if not args.candidates.exists():
        raise ValueError(f"candidates path does not exist: {args.candidates}")
    pack = load_pack(args.pack)
    formats = ("instruct", "messages") if args.format == "both" else (args.format,)
    usage = None
    max_repeat = 1
    if args.usage is not None:
        if args.max_repeat < 1:
            raise ValueError("--max-repeat must be positive")
        usage = json.loads(args.usage.read_text(encoding="utf-8"))
        if not isinstance(usage, dict):
            raise ValueError(f"{args.usage} is not a usage report")
        max_repeat = args.max_repeat
    exams = []
    if args.exam_manifest is not None:
        if args.sources is None:
            raise ValueError("--exam-manifest requires --sources")
        manifest = json.loads(args.exam_manifest.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"{args.exam_manifest} is not a split manifest")
        exams = exam_texts(manifest, args.sources)
    report = export_lora(
        pack,
        args.candidates,
        load_corpus(args.holdout),
        args.out,
        formats=formats,
        threshold=args.threshold,
        allow_empty_holdout=args.allow_empty_holdout,
        usage=usage,
        max_repeat=max_repeat,
        exam_texts=exams,
    )
    for row in report["written"]:
        print(f"lora {row['id']}")
    for row in report["rejected"]:
        print(f"rejected {row['task_id']}: {'; '.join(row['reasons'])}")
    print(f"{len(report['written'])} written, {len(report['rejected'])} rejected")
    for kind, path in report["outputs"].items():
        print(f"{kind}: {path}")
    if not report["written"] or report["rejected"]:
        return 1
    return 0


def _analyze(args: argparse.Namespace) -> int:
    graphs = [(str(path), load_graph(path)) for path in args.graph]
    report = analyze_graphs(graphs, hops=args.hops, top=args.top, sources=args.sources)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_path = args.summary or args.out.with_suffix(".md")
    summary = render_summary(report)
    summary_path.write_text(summary, encoding="utf-8")
    print(f"concepts {len(report['concepts'])}, paths {len(report['paths'])}, weights {len(report['weights'])}")
    print(f"report: {args.out}")
    print(f"summary: {summary_path}")
    return 0


def _split(
    args: argparse.Namespace,
    *,
    project_check: Callable[[dict, str], dict | None] = project_check,
) -> int:
    report = json.loads(args.usage.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"{args.usage} is not a usage report")
    if args.max_repeat < 1:
        raise ValueError("--max-repeat must be positive")
    if args.tasks is not None and args.sources is None:
        raise ValueError("--tasks requires --sources")
    if args.train_tasks is not None and args.sources is None:
        raise ValueError("--train-tasks requires --sources")
    manifest = build_manifest(
        report.get("concepts") or [],
        sources=args.sources,
        max_repeat=args.max_repeat,
        corpus=args.corpus,
    )
    if args.train_tasks is not None:
        trained = write_training_tasks(
            manifest,
            args.sources,
            args.train_tasks,
            domain=args.domain,
            project_check=project_check,
        )
        print(f"train-tasks {len(trained)}")
    if args.tasks is not None:
        written = write_exam_tasks(
            manifest,
            args.sources,
            args.tasks,
            domain=args.domain,
            train_tasks=args.train_tasks,
            project_check=project_check,
        )
        print(f"tasks {len(written)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary = args.out.with_suffix(".md")
    summary.write_text(render_manifest(manifest), encoding="utf-8")
    print(
        f"exam {manifest['distinct_exam_files']}, "
        f"train {manifest['distinct_train_files']}, "
        f"weights {len(manifest['usage_weights'])}"
    )
    print(f"manifest: {args.out}")
    return 0


def _cases(args: argparse.Namespace) -> int:
    report = json.loads(args.usage.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"{args.usage} is not a usage report")
    plan = plan_cases(report.get("concepts") or [], cases=args.cases, concept_count=args.concepts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    summary_path = args.out.with_suffix(".md")
    summary_path.write_text(render_case_plan(plan), encoding="utf-8")
    print(
        f"{plan['concepts']} concepts, {plan['cases']} requested by weight, "
        f"{plan['assigned']} assigned"
    )
    print(f"plan: {args.out}")
    print(f"summary: {summary_path}")
    return 0


def _packs(args: argparse.Namespace) -> int:
    packs = list_packs(args.dir)
    if not packs:
        print(f"no packs in {args.dir}")
        return 1
    for pack in packs:
        print(f"{pack.domain}\twriter={pack.writer}\tpatterns={len(pack.patterns)}")
    print(f"graphify {GRAPHIFY_PYTHON} @ {GRAPHIFY_COMMIT}")
    return 0


def _candidate_dirs(single: list[Path], directory: Path | None) -> list[Path]:
    found: list[Path] = []
    for path in single:
        found.extend(iter_candidates(path))
    if directory is not None:
        found.extend(iter_candidates(directory))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in found:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    if not unique:
        raise ValueError("no candidate.json found")
    return unique


def _check_threshold(threshold: float) -> None:
    if not 0 < threshold <= 1:
        raise ValueError("--threshold must be between 0 and 1")


if __name__ == "__main__":
    sys.exit(main())
