# Usage engine

`analyze` turns one graph per source into one domain report. The report scores the concepts and call paths the project code actually uses, and it assigns a training weight to each file. `lora --usage` records that weight on the row and writes the row once.

The command does not call Graphify and it does not read a pack. Embabel and Drivine are two runs. Pass every source graph for one domain, and no graph from another domain.

## One graph per source

Extract each source on its own:

```bash
graphify extract /path/to/repo-a --code-only --out graphify-out/repo-a
graphify extract /path/to/repo-b --code-only --out graphify-out/repo-b
```

Graphify writes `graphify-out/<source>/graphify-out/graph.json`. The path inside that file is relative to the source, so `src/Helper.java` in repo A is not `src/Helper.java` in repo B.

Join the sources:

```bash
PYTHONPATH=src python3 -m slm_test_gen analyze \
  --graph graphify-out/repo-a/graphify-out/graph.json \
  --graph graphify-out/repo-b/graphify-out/graph.json \
  --out usage/domain.json
```

Repeat `--graph` once for every source. The command writes `usage/domain.json` and `usage/domain.md`. `--summary` chooses a different markdown path.

The source name is the directory above `graphify-out` when the file is `graphify-out/graph.json`. In the layout above, the sources are `repo-a` and `repo-b`. Any other `graph.json` takes the name of its parent directory. If two graphs would share a name, the later ones are numbered `name-2`, `name-3`.

## How items are chosen and ranked

The report is a ranking of practitioner usage. It answers which concepts outside code calls, not which helpers the framework calls inside its own package, and not which types exist so that other code can extend them. One run is one domain. Concepts from two domains are never placed on the same list.

Selection, in order:

1. Drop a node marked `external: true` or `type: external`. A JDK import cannot outrank project code.
2. A call counts when its confidence is `EXTRACTED`, or when the edge stores no confidence. When confidence is set to another value, including `INFERRED`, that call is skipped. A call to a method counts for that method and for the type that owns it. Ownership is a `method` edge from the type to the method.
3. Ignore `contains`, `imports`, `references`, and every other relation. `implements` and `inherits` are extension. They are stored as `extended` and do not raise the score.
4. A caller counts only when it sits outside the concept's package and it is not a test file. The package is the file's directory after the longest conventional source root (`src/main/java/`, `src/main/kotlin/`, `src/main/scala/`, `src/main/python/`, `src/test/java/`, `src/test/kotlin/`, `src/main/`, `src/test/`, `src/`). That root is stripped at the leftmost match, including when a module directory sits in front of it, so `module/src/main/kotlin/com/example` and `module/src/test/kotlin/com/example` are the same package. A module named like the repository is prefixed: `dice/src/...` is stored as `dice/dice/src/...`. An already-qualified path, such as `dice/dice/src/...`, is not prefixed again. Two files in the resulting directory are the same package. A call from another source is always outside the package. A same-package call is internal framework code. It is stored as `internal` and does not raise the score. Test files do not count. Directory markers, compared case-folded, are `src/test/`, `src/commonTest/`, `src/androidTest/`, `src/jvmTest/`, `src/jsTest/`, `src/iosTest/`, and `tests/`. Filenames `*Test.java`, `*Test.kt`, `*Test.kts`, `*Tests.java`, and `*Tests.kt` use the original case. Also `*.spec.ts`, `*.test.ts`, `*.spec.tsx`, `*.test.tsx`, `*.spec.js`, `*.test.js`, `test_*.py`, and `*_test.py`.
5. Drop a concept that no outside file calls. A type that is only implemented, inherited, or called from its own package is not ranked.
6. When `--sources` is set, drop a concept whose declaration does not reparse as its own AST. A class, interface, or function that parses stays. A YAML key, a missing file, and a slice that is not a declaration go away. Omit `--sources` only when the graphs have no files on disk.

Rank is the number of distinct outside caller files. A concept is kept when that number is at least two. One caller is a single use, not repeated use. The same bar applies to a call path: it is kept when at least two files start it. Ties break by label, then source, then definition path, then node id. The report contains every concept and path that clears that bar. The count is whatever the graphs produced. There is no preset count. `--top`, when passed, limits the written tables; the weight table still covers every ranked concept.

A call path is the sequence of labels along `calls` edges. `--hops` is the length, from 1 to 3, default 2. A path is kept when its first hop leaves the caller's package. Later hops may stay inside the framework. The path score is the number of distinct project files that start it. Paths that share the same labels are joined across the sources in the run. Ties break by the label sequence, then by node id. Definitions stay in their own source.

Caller files are written `source/relative-path`, so the source stays visible. The definition file is evidence of where the concept lives. The callers are the usage.

Training weight for a file is the highest score of a concept defined in that source and file. A file that defines no ranked concept weighs 1. The same relative path in two sources stays two rows.

`cases` takes every ranked concept in that order. That set is the concepts the report kept, each of them already used from at least two outside files. `--cases` is the budget. Each concept's example count is its share of that budget by score, using the largest remainder, so the counts add up to `--cases`. One concept may receive 75 examples and another 110. Equal scores are the only case where every concept receives the same count. `--concepts`, when passed, limits how many of the ranked concepts share the budget. An example is one outside caller file. When a concept has fewer callers than its quota, the plan keeps every caller it has and records both the quota and the number assigned. It does not invent callers.

## The document

`usage/domain.md` is the summary to freeze before a train/test split. It has four sections.

Graphs lists every `graph.json` that was joined.

Concepts. Every concept with repeated use:

| Score | Internal | Extended | Concept | Source | Defined in | Used by |
| --- | --- | --- | --- | --- | --- | --- |
| 12 | 4 | 0 | Action | `repo-a` | `src/Action.java` | 4 files: `repo-a/b/Run.java`, ... |

Training weights, one row per source and file that defines a ranked concept. The weight is the highest concept score defined in that source and file. The same relative path in two sources stays two rows.

| Weight | Source | File | Concept |
| --- | --- | --- | --- |
| 12 | `repo-a` | `src/Action.java` | Action |
| 3 | `repo-b` | `src/Action.java` | Action |

Common paths. Every path with repeated use:

| Score | Path | Started by |
| --- | --- | --- |
| 4 | `.run()` -> `Action` | 4 files: `repo-a/b/Run.java`, ... |

`usage/domain.json` is the machine record. `graphs` is the list of graph paths. `concepts` and `paths` are the top tables. `weights` is the full weight table. Each concept and weight row has `source`, `graph`, and `source_file`. `used_by` on a concept or path lists `source/relative-path`.

## Training weights

```bash
PYTHONPATH=src python3 -m slm_test_gen lora \
  --pack packs/drivine \
  --candidates discoveries/drivine/training \
  --holdout examples/holdout \
  --out lora-out/drivine.jsonl \
  --format instruct \
  --usage usage/domain.json \
  --max-repeat 8
```

The cited file is `discovery.cited_file` on the candidate. The lookup is:

- `repo-a/src/Action.java` selects that source and file.
- `src/Action.java`, when it occurs in more than one source, uses the higher weight. Name the source when the row must stay with one repository.
- A file that is not in the report weighs 1.

`weight` is written on the row. The row is written once. `--max-repeat` is accepted so older commands still run, and it does not add copies.

Without `--usage`, instruct rows stay `id`, `topic`, `instruction`, and `response`. `--max-repeat` applies only when `--usage` is set.

## Test cases

`--cases` is the number of test cases. The concepts are the ranked concepts in the usage report. The share follows the usage score, so one concept may receive 75 examples and another 110. The example counts add up to `--cases`. Equal scores are the case where every concept receives the same count.

An example is a file that uses the concept. The quota is the target. A concept used by fewer files than its quota keeps the files it has.

```bash
PYTHONPATH=src python3 -m slm_test_gen cases \
  --usage usage/domain.json \
  --cases 5000 \
  --out cases/domain.json
```

That writes `cases/domain.json` and `cases/domain.md`. One usage report is one domain, so Embabel and Drivine each get their own `--cases` run.
