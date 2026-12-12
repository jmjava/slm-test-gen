# slm-test-gen

Builds holdout tasks and LoRA training rows for more than one SLM domain. Embabel and Drivine are the first packs. A new domain is another pack.

Graphify finds code patterns. The admission gate decides what can be scored. LoRA rows come only from the training side of that split.

This repo does not train a model and it does not run Fornax. [slm-inference-lab](https://github.com/jmjava/slm-inference-lab) scores a holdout directory. Training runners stay in [embabel-slm](https://github.com/jmjava/embabel-slm) and [drivine-slm](https://github.com/jmjava/drivine-slm).

## Split

| Side | What it is | Command |
| --- | --- | --- |
| Test | A candidate whose cited file is not in the training tree | `discover`, then `admit` |
| Training | A candidate cited in the training tree, or whose bytes match a training file | `discover`, then `lora` |

`admit` accepts `split: test`. `lora` accepts `split: training`. A row cannot be written to both outputs.

A test candidate is admitted only when `known_good` passes the pack oracle, `known_bad` fails it, the prompt does not contain the answer, and the prompt is not a near-duplicate of the training corpus. A LoRA row is written only when `known_good` passes (or the pack has no oracle for that candidate), the instruction does not contain the answer, and the instruction is not a near-duplicate of the holdout prompts.

## Commands

```bash
PYTHONPATH=src python3 -m slm_test_gen admit \
  --pack packs/embabel \
  --candidate examples/embabel/forecast-city \
  --corpus examples/corpus/embabel \
  --out holdout/embabel

PYTHONPATH=src python3 -m slm_test_gen admit \
  --pack packs/drivine \
  --candidate examples/drivine/sum-counts \
  --corpus examples/corpus/drivine \
  --out holdout/drivine

PYTHONPATH=src python3 -m slm_test_gen discover \
  --pack packs/embabel \
  --source-root examples/source/embabel \
  --train-root examples/train/embabel \
  --graph-fixture examples/fixtures/embabel-graph.json \
  --out discoveries/embabel

PYTHONPATH=src python3 -m slm_test_gen lora \
  --pack packs/drivine \
  --candidates examples/training/drivine \
  --holdout examples/holdout \
  --out lora-out/drivine.jsonl \
  --format both
```

`discover` without `--graph-fixture` runs Graphify. `--graphify-client cli` calls the `graphify` executable (`extract --code-only`, then `query`). `--graphify-client python` runs `python -m slm_test_gen.graphify_client`, pinned to `graphifyy==0.9.129` (Graphify-Labs/graphify `464e551a0dea57f821965c5b2085ab0aa99dfc53`). Install that package before using the Python client. The fixture flag replays a citation list and does not import Graphify.

LoRA `--format instruct` writes `id`, `topic`, `instruction`, and `response`, the same fields as `drivine-slm/data/drivine_instruct.jsonl`. `--format messages` writes a chat `messages` array for TRL, Unsloth, or Axolotl. `--format both` writes both files. The pack's `lora.system` is included only on the messages rows.

Point `slm-inference-lab` at the admitted directory with `--tasks`. Embabel specs are `{task_id}.json`. Drivine specs are `{task_id}/task.json` plus the fixture and oracle script from the candidate. Known answers stay in the candidate folder.

## Add a domain

Create `packs/<domain>/pack.json`:

- `domain` and `writer`. Use `embabel_spec` or `drivine_task` when the scorer already has a schema. Use `envelope` for a new schema.
- `oracles`: `regex_files`, `file_equals` (including `file_sha256`), and `command`. A command's `{answer_dir}`, `{task_dir}`, `{work}`, and `{answer_files}` placeholders are filled at run time. `include` copies files from the candidate into the work directory.
- `patterns`: Graphify `question`, the test `prompt`, and a `training_prompt` that may contain `{path}`.
- `lora.system`: optional system message for the chat export.
- `spec_template`: the spec written onto discovered candidates. Leave oracle fields empty there until a candidate has a real check. An empty check list skips that oracle. A test candidate with no oracle is not admitted.

A candidate folder holds `candidate.json`, `known_good/`, and, for holdout admission, `known_bad/`. Set `split` to `test` or `training`. A missing split is `test`, so it cannot be exported as LoRA.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
