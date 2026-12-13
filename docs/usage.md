# Usage engine

`analyze` turns one graph per source into one domain report. The report scores the concepts and call paths the project code actually uses, and it assigns a training weight to each file. `lora --usage` repeats training rows by that weight.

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

## What is scored

A node marked `external: true` or `type: external` is dropped. A JDK import cannot outrank project code.

A concept's score is the number of distinct project files with an incoming `calls` edge. A call to a method counts for that method and for the type that owns it. Ownership is a `method` edge from the type to the method. `contains` and `imports` do not count. The definition file counts only when some project file, including that file, calls the concept.

A call path is the sequence of labels along `calls` edges. `--hops` is the path length, from 1 to 3, default 2. A path's score is the number of distinct project files that start it. Paths that share the same labels are joined across every source in the run. Definitions stay in their own source.

Caller files in the report are written `source/relative-path`, so the source stays visible.

## The document

`usage/domain.md` is the summary to freeze before a train/test split. It has four sections.

Graphs lists every `graph.json` that was joined.

Concepts, capped by `--top` (default 50):

| Score | Concept | Source | Defined in | Used by |
| --- | --- | --- | --- | --- |
| 12 | Action | `repo-a` | `src/Action.java` | 4 files: `repo-a/b/Run.java`, ... |

Training weights, one row per source and file. This table is not capped by `--top`. The weight is the highest concept score defined in that source and file. The same relative path in two sources stays two rows.

| Weight | Source | File | Concept |
| --- | --- | --- | --- |
| 12 | `repo-a` | `src/Action.java` | Action |
| 3 | `repo-b` | `src/Action.java` | Action |

Common paths, capped by `--top`:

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

`weight` is written on the row. The row is repeated `weight` times, and `--max-repeat` caps the copies (default 8). The recorded weight stays the full score when the copies are capped.

Without `--usage`, instruct rows stay `id`, `topic`, `instruction`, and `response`. `--max-repeat` applies only when `--usage` is set.
