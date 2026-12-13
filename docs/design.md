# Design

This process supports one claim: after training on examples of a concept, the model does better on a new example of that same concept. The exam is frozen before the first score. The untrained model is scored on that exam first. Citations for the work this follows are in [references.md](references.md).

Embabel and Drivine stay separate. Official upstream repositories are the corpora. A file is training or exam, never both.

## What each step follows

1. **Rank repeated practitioner use.** `analyze` keeps a concept when at least two project files call it from outside its package. Same-package calls, `implements`, and `inherits` do not raise the score. There is no preset concept count. `analyze --sources` then drops a concept whose own declaration does not reparse as an AST, so a YAML key or a mid-function slice cannot rank. This follows CodeScholar: keep API uses that recur in real programs, and prefer the ones practitioners call. The contract is [usage.md](usage.md).

2. **Hold out an example, not the concept.** For each ranked concept, one caller file is the exam item and at least one caller file stays in training. A heavier concept may contribute more exam items while most of its callers stay in training. If a concept would have no training file left, it is not an exam concept. The model can answer because it saw other examples of that concept. Zhou et al. show why an exam item that was also a training item inflates the score.

3. **Remove near-copies before the exam is sealed.** Exact file identity is already a split rule. The file-text check follows The Stack: tokenize on word characters, 5-grams, MinHash with 256 permutations and a fixed seed, then exact Jaccard. Files above 0.85 are the same item. Token-for-token equality is a copy even under 10 tokens, so an indented exam file is not a second training item. Riddell, Ni, and Cohan show why surface overlap is not enough for code. Their paper uses Dolos. This repository uses an in-process tree-sitter fingerprint with identifiers replaced by a hole: a renamed declaration of the same shape is a clone. The prompt Jaccard check stays as a second gate. It is not the file check.

4. **Score behavior, and ignore formatting.** `file_equals` compares both sides after stripping each line and dropping blank lines (`same_text` in `oracles.py`). Indentation, a leading newline, and trailing space pass. A different token fails. `known_good` must pass and `known_bad` must fail for a real difference. The prompt must not contain `known_good`. This follows LiveCodeBench, which strips lines before comparing output, and EvalPlus, which scores functional correctness rather than a byte match to one solution. Aleithan et al. show the failure mode to avoid: a prompt that already contains the solution.

5. **Freeze, then measure the change.** Seal the file lists, the prompts, and the checker. Score the untrained model. Train on the training rows. Score the same exam. Report distinct training files separately from rows repeated by usage weight. The untrained score is the allowance for public code the base model may already have seen. LiveCodeBench uses a cutoff for the same reason. This repository does not train and does not rescore the published Phi-4 exam.

## What the commands do today

`analyze` performs step 1. Pass `--sources` on a paper run so a concept that does not reparse is dropped before weights are built. `split` performs step 2 and writes the freeze manifest: disjoint exam and training lists, the concepts that have both, distinct file counts, and the repeated-row count. `split --tasks` writes one exam candidate per concept. The prompt names the concept and does not contain the file. `known_good` is the file. `known_bad` changes one token.

`admit` requires `known_good` to pass, `known_bad` to fail, and the prompt to omit the answer. `lora` rejects a training prompt that is a near-duplicate of a sealed holdout prompt. `lora --exam-manifest` also rejects a training file that is a near-copy of an exam file. `lora --usage` repeats training rows by weight. `file_equals` uses the formatting rule in step 4.

`discover` still classifies by byte hash and the pack prompt. It is not the exam split. Training and the untrained-then-trained score stay outside this repository. The manifest is the handoff.
