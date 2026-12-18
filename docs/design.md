# Design

This process supports one claim: after training on examples of a concept, the model does better on a new example of that same concept. The exam is frozen before the first score. The untrained model is scored on that exam first. Citations for the work this follows are in [references.md](references.md).

Embabel and Drivine stay separate. Official upstream repositories are the corpora. A file is training or exam, never both.

The target is one pipeline. A result counts only when every point below is closed on the same export. This tree does not finish that target. The Phi-4 dose study stays closed. No score and no fit run on the old tasks.

## The eight-point target

1. **The picker is the tested one.** A call counts when the edge is extracted, or when the graph stored no confidence. When confidence is set to another value, the call is skipped. Test files do not count. The longest conventional source root is stripped even when a module directory sits in front of it. A module that shares the repository name is qualified onto the checkout path, and an already-qualified path is left as it is. The contract is [usage.md](usage.md).

2. **One caller file is one item.** A file is training or exam. Each exam task uses a caller file no other task uses. The prompt names the concept and the file that defines it, and it does not contain a caller.

3. **Correct means the project tests pass.** The answer compiles against that domain's upstream project. A test that fails without the answer passes with it. A stub that only mentions the concept fails. A caller that uses the instance, as in `client.run()` after a `Client` parameter, is a legal use. `known_bad` fails the same test. Admission and the lab run one checker: `python -m slm_test_gen.judge`.

4. **A copied training answer does not pass.** At score time, an answer that is a near-copy of a training caller is rejected.

5. **Exposure is measured before any fit.** The manifest records the upstream commits and every exam file that shares a 10-gram with a training file. The untrained model is scored on the sealed exam first. That score is the allowance for public code the base model may already contain.

6. **Training rows face the same test.** A row is kept when its caller passes the check and the renamed concept fails it. The fit starts after the untrained score exists.

7. **The sources are in [references.md](references.md).** Every paper this pipeline follows is written there, including BigCodeBench, SWE-bench, SWE-bench+, Dolos, Magicoder, OpenCodeInstruct, the Qwen2.5-Coder report, the Qwen3-Coder-Next card, Graphify, tree-sitter, Mockito's inline mock maker, and Allamanis on duplication and idioms.

8. **The seal is that export.** It records the tool commit, the upstream commits, the model digest, the checker `python -m slm_test_gen.judge`, `checker_hash`, and `tool_dirty`. `seal_record.write_seal` writes that JSON for a complete record whose tool tree is clean, and it refuses any path that resolves inside the published exam. An existing destination is left in place. The seal already published stays the old protocol.

## In this tree

- The picker in `analyze` follows point 1.
- `split --tasks` writes one exam task per concept. The check is `uses_concept`. `known_good` is the held-out caller, and `known_bad` is that caller with the concept renamed. The task records `behavior_test: not_configured`.
- `split --train-tasks` writes one training task per caller that passes the call check. The training task stores `known_good` and the same `uses_concept` check, with `behavior_test: not_configured`.
- `write_exam_tasks` and `write_training_tasks` accept `project_check`. A dict from that hook is appended to `spec.checks`, and that task's `behavior_test` becomes `configured`. When every written exam task is configured, the manifest's `behavior_test` becomes `configured`. The `split` command leaves the hook unset.
- Admission and the lab score `uses_concept` through `python -m slm_test_gen.judge`. The shared checker is a pre-filter until every exam task carries a `project_test`. The lab also scores `file_equals`. A `project_test` check raises `project_test is not run by the lab`. A check type outside those three raises `check type '...' is not run by the lab`.
- The manifest records `upstream_commits`, `shared_10gram_pairs`, `usage_weights`, and `pretraining_overlap`. `shared_10gram_pairs` lists exam files that share a 10-gram with a training file. `pretraining_overlap` is the string `not_configured` until `split --corpus` names a directory. With a directory it records `corpus_root`, `corpus_sha256` over sorted relative paths and sizes, and the shared 10-gram pairs. Files larger than 1,000,000 bytes stay out of the text comparison. The published exam directory stays out of that walk.
- `score_allowed` returns when `behavior_test` is `configured`, `exam_sha256` is 64 hex characters, the exam real path is outside the published exam, the model digest and checker are set, and MemAvailable is at least 56,000,000 kB.
- `fit_allowed` reads one score file. With `seal_path`, `exam_sha256` and `model_digest` must equal the seal. No Qwen trainer calls this function.

## Still open

- Exam tasks from `split` carry `uses_concept` and `behavior_test: not_configured`. `behavior_test` becomes `configured` once `project_check` adds a check to every written exam task. The lab's `Evaluation` rejects `project_test` with `project_test is not run by the lab`, and it rejects any other unknown check type the same way.
- `upstream_behavior.project_check` returns a `project_test` for a top-level Java or Kotlin class, an exported TypeScript function, or an exported TypeScript class. It returns nothing for interfaces, enums, records, abstract and sealed types, and declarations that are not exported. Real runs: Verbosity good 0 and stub 2, JvmType good 0 and stub 2, parseExactIntegers good 0 and stub 1, ObjectUtils good 0 and stub 1. `split` still leaves the hook unset, so those checks are not on the exam tasks and `behavior_test` stays `not_configured`.
- The untrained score has not been run.
- The last review measured MemAvailable at 42.1 GB. That reading sits under the 56,000,000 kB gate, so `score_allowed` refuses a score from it.
- The published seal is still the old protocol. `write_seal` refuses a path whose real path is `/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam` or a file inside it.
- The fit gate is waiting on a score file. No Qwen trainer exists to call it.

## What the commands do today

`analyze` performs point 1. Pass `--sources` on a paper run so a concept that does not reparse is dropped before weights are built.

`split` writes the freeze manifest: disjoint exam and training lists, the concepts on each side, distinct file counts, `usage_weights`, `upstream_commits`, `shared_10gram_pairs`, `pretraining_overlap`, and `behavior_test: not_configured`. `split --corpus` names the pretraining directory. `split --tasks` writes one exam candidate per concept, each with its own caller file. `split --train-tasks` writes one training row per caller. `known_good` is the caller span. On an exam task, `known_bad` renames the concept inside that span. The check is `uses_concept`. A training row is a caller that passes that check.

`admit` requires `known_good` to pass, `known_bad` to fail, and the prompt to omit the answer. The lab scores with the same judge. `lora` rejects a training prompt that is a near-duplicate of a sealed holdout prompt. `lora --exam-manifest` also rejects a training file that is a near-copy of an exam file. `lora --usage` records the weight on the training row and writes that row once. `file_equals` remains a formatting comparison for checks that still ask for one string.

`discover` classifies by byte hash and the pack prompt. The manifest is the handoff for the exam split. A new seal is a later export. `seal_record.write_seal` writes it when `behavior_test` is `configured`, `untrained_score` contains a number, `checker_hash` matches the installed checker, `tool_dirty` is false, and the destination is a new file outside the published exam.
