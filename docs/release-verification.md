# Release verification

`tutorials/gliner_ner_colab.ipynb` (`E2E`, `GUIDED`, **standalone** carrier, DIMER Notebook Specification 2.2) is a
**release candidate** until the exact notebook revision has executed top-to-bottom, in one pass and with no manual
restart, in a clean supported runtime. Unit tests, JSON validation, code-cell compilation, the generator parity
checks and `tools/validate_release_assets.py` are necessary checks but are **not** runtime evidence. This file is the
durable release-gate record for the notebook.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or
  execution counts; no unresolved placeholder markers; every code cell is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E` profile, the notebook-spec version and
  the standalone carrier; `metadata.dimer` declares that profile, spec `2.2`, a pedagogical mode, `standalone: true`
  and `generated_from` (repository, revision, module SHA-256, generator);
- the standalone carrier (ST1–ST6, PAR1–PAR3): no clone, repository install or repository import on the primary
  path; three cells tagged `embedded_module` (`metrics.py`, `pipeline.py`, `samples.py`, in dependency order), each
  equal to its module after the generator's documented rewrites plus one collapsed `# @title Infrastructure:` line;
  the inline `MANIFEST` and `ENCODER_MANIFEST` equal to the committed manifests; the inline `PINS` equal to the
  `pyproject.toml` pins; the notebook byte-identical (on LF) to `tools/build_notebook.py` output;
- the isolated runtime (GL-M1): exactly two kernel cells — the install cell, which verifies the pinned `uv` wheel by
  size and SHA-256, creates a managed CPython 3.12.12 environment and installs the carried hash-locked
  `tutorials/requirements-colab.lock.txt` with `--require-hashes --only-binary :all:` on Linux x86_64 only, and the
  router that sends every later cell to one persistent worker in that environment; the worker's `google.colab` stubs
  carry a module spec;
- the guided layer (GL-M4): audience, task contract, how-to-use, roadmap, six predictions, seven What-to-notice
  notes with worked answers, the Section 11 change-one-thing activity, troubleshooting, glossary and conclusion
  template; Sections 1–3 code cells titled `Infrastructure` and collapsed;
- the profile-specific calls and outputs: both snapshots staged and verified, `load_warnings` printed,
  `reset_to_pretrained()` before Sections 5 and 6, `validate_dataset` / `split_ner_dataset` / `split_label_coverage`
  with the active label set, the BYOD fields (`USE_BYOD`, `BYOD_PATH`, `BYOD_LABELS`, `BYOD_INFERENCE_TEXT`), the
  record schema and limits printed before the upload, `pipe.adapt(..., labels=LABELS)` with the trainable/frozen
  counts printed, the evaluation report labelled as tutorial evidence, `detect` with its output-contract checks, the
  adapter export and the reload check over every adapter tensor and every validation sentence, and the four
  `outputs/` files; no bare `assert` in learner cells; stale text removed by the review fixes may not return;
- forbidden patterns (credential-in-URL, `git clone` / `github.com` / repository import on the primary path, a mutable
  `revision='main'`, direct `gliner`, `transformers` or `huggingface_hub` use outside the carried module cells,
  `trust_remote_code=True`, `pickle.load`, `torch.load(` without `weights_only=True`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter, heading order and immutable provenance; weight facts against the manifests.

CI also runs `ruff check src tests tools`, `tools/build_notebook.py --check` and the offline unit suite (no weights,
no torch in CI; torch-dependent tests skip). These are source and unit checks, **not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | fresh Colab CPU or GPU runtime, Linux x86_64 | The runtime the tutorial is written for; a one-pass **Run all** here is promotion evidence |
| Kaggle kernel or an equivalent fresh Linux container | fresh CPU or GPU container; the committed notebook executed verbatim, cell by cell, in one kernel, with **no repository checkout** | Clean-room executor of the same class; promotion evidence when it completes in one pass |
| Local harness (pre-flight only) | workstation, sequential cell executor with `DIMER_NOTEBOOK_CI_PREINSTALLED=1` (install and routing skipped) | Builder pre-flight to catch defects; **not** a supported runtime and not promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact commit under review and confirm static CI is green on it;
2. open that exact notebook revision in a fresh Linux x86_64 runtime (Colab, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, no `dimer_isolated_env/` folder and no pre-staged files
   under `weights/gliner-multi-v2.1/` or `weights/mdeberta-v3-base-tokenizer/`;
3. choose **Run all** once, with every form field at its default (`USE_BYOD = False`, `BYOD_PATH = ''`,
   `BYOD_LABELS = ''`, `BYOD_INFERENCE_TEXT = ''`, `VAL_FRACTION = 0.25`, `SEED = 42`, `EPOCHS = 3`,
   `LEARNING_RATE = 5e-5`, `BATCH_SIZE = 4`), and do not edit any cell;
4. confirm that **every code cell completed in that one pass with no restart and no error output**; a run that needed
   a restart or a second pass is recorded as such and is not promotion evidence;
5. check each section's output against the notebook:
   - Section 1: the install cell prints the isolated environment, `isolated_python` 3.12.12 and 63 locked packages;
     the router reports the worker pid; the runtime record shows `NOTEBOOK_SOURCE.repository_revision` equal to
     `metadata.dimer.generated_from.revision` and `torch` 2.14.0, `transformers` 5.20.2, `gliner` 0.2.30;
   - Section 3: both inline manifests asserted, 3 GLiNER files and 4 encoder files fetched (empty start) and
     verified, the pipeline loaded on the reported device; the following cell prints `load_warnings`;
   - Section 4: the record schema and limits, 24 records split 18 / 6, span counts per label on each side with no
     label missing from validation, and four rejected probes;
   - Section 5: the per-label baseline table (micro F1 0.6857 on CPU and in the 2026-09-17 T4 record);
   - Section 6: 11,418,112 trainable and 277,531,392 frozen parameters and a three-epoch history;
   - Section 7: the adapted table, the deltas (+0.2332 micro F1 in the CPU check and the T4 record), the `Reading:`
     line and `outputs/gliner_ner_evaluation_report.json`;
   - Section 8: entities for the sample sentence with all three contract checks `True`;
   - Section 9: `outputs/gliner_ner_adapter.safetensors` (26 tensors), `tensors_identical` equal to `tensors_compared` and every
     sentence identical;
   - Section 10: `outputs/gliner_ner_result.json` and `outputs/gliner_ner_entities.csv` listed with the other two files;
   - Section 11: one row in the run table;
6. for the BYOD gate (REL12), run once more with `USE_BYOD = True` and a valid `.json`/`.jsonl` file of at least 14
   records with its own label set and `BYOD_INFERENCE_TEXT`, and once with an invalid file (for example a CSV), and
   record that the invalid file stops in Section 4 with a message naming the rule;
7. record the notebook Git blob id, commit, runtime (platform, GPU or CPU, Python, PyTorch, Transformers, gliner,
   device), whether the cache, the isolated environment and both weights directories were clean, whether a restart
   was needed, the wall time, the produced outputs and the Section 5/7 metrics in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release.

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `gliner_ner_colab.ipynb` | `58ee5df` / `ecbaee8862f1` | 2026-09-17 | Kaggle T4 (`kurtvalcorza/dimer-nb2-gliner-ner` v2) | Completed **only after a manual restart** after the install cell (12/12 ok in the second pass): not a one-pass Run all, not promotion evidence |
| `gliner_ner_colab.ipynb` | `e6b23f8` / `fffcf3fd` | 2026-10-29 | Google Colab CLI sequential execution, fresh VM, Tesla T4 (not a browser Run all) | **One pass, no restart, 0 errors** — 16/16 code cells, default settings only, 134.5 s; scripted DAT20 refusal (2026-10-29, `USE_BYOD=True;BYOD_PATH='/etc/hostname'`): exactly one `Refused:` line at `gliner_ner-19`, no traceback; evidence in `docs/verification/2026-10-29-colab-t4/` and `docs/verification/2026-10-29-colab-t4-refusal/` (see "Recorded executions") |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/gliner_ner_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/gliner_ner_colab.ipynb`). Wall times are the sum of per-cell times reported by the
executor and include installs and the model download; they are measurements for the stated runtime, not general
estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-17 | `58ee5df` / `ecbaee8862f1` | Kaggle T4 (`kurtvalcorza/dimer-nb2-gliner-ner` v2) | Default sample path of the previous notebook version (in-kernel pinned install) | 298.7 s | **Passed after a manual restart** after the install cell (the in-kernel install replaced loaded packages); +0.2332 micro F1; adapter reloaded. Not a one-pass Run all; not promotion evidence |
| 2026-10-04 | `fe3d5ba` / `87a15e765580` | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (not a browser Run all) | Default sample path, every form field at its default | 142.8 s | **One pass, no restart, 0 errors**, 16/16 code cells; baseline micro F1 0.6857 → adapted 0.9189 (+0.2332); adapter reload 26/26 tensors, 7/7 sentences |
| 2026-10-25 | `999aa42` / `ee9317cc7bbf` | Colab CLI sequential execution, fresh Colab Tesla T4 (not a browser Run all) | Default sample path, every form field at its default; safetensors adapter | 131.0 s | **One pass, no restart, 0 errors**, 16/16 code cells; baseline micro F1 0.6857 → adapted 0.9189 (+0.2332); `gliner_ner_adapter.safetensors` reload 26/26 tensors, 7/7 sentences |
| 2026-10-29 | `e6b23f8a36893e762c289631ab6cc3f56b0d3dd2` (PR head) / blob `fffcf3fd72a30e222d057ce8d73f795b6df7aafa` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) | Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-gliner-e6b23f8-3524`); not a browser `Run all`; the CLI records no execution counts, so order is evidenced by `exec.log`; the committed blob fetched at the 40-character SHA and Git-blob verified, input unchanged | Default path, form fields at their defaults, no overrides | 134.5 s | **One pass, no restart, 0 errors** (`verdict` `PASS`); 16/16 code cells in order (`exec.log`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`; VM released (`stop_verified`). Printed: `run   epochs  learning_rate  seed  epoch1_loss  baseline_F1  adapted_F1  adapted_macro`; `1          3          5e-05    42      11.2028       0.6857      0.9189         0.9188`; `{'reload_parity': {'adapter_tensors': {'tensors_compared': 26, 'tensors_identical': 26, 'differing': []}, 'sentences_compared': 7, 'sentences_identical': 7}}`. Evidence `docs/verification/2026-10-29-colab-t4/`, SHA-256 captured → committed: `gliner_ner_colab_e6b23f8_colab-cli-t4_default.ipynb` `c33720ae989532a8dbcfa552ec5fe2d5392778046a9722bb3f834e313cb3089e` → unchanged (no local path); `exec.log` `e54186ff8e3c244fb09c8b1f8882558afece34739c14ecda58c9e4d6248eb616` → `0f00391b4181ffc48f98636554c15033c6842f79a19be81bbd410ab9b1b54e67` (2 local-path replacements); `run_summary.json` `f6ed971c0eb6a1d7ee07e0ef899cab6eacfd28261e1a4f6bd05ade23611e2f2c` → unchanged (no local path). Not exercised: an accepted BYOD input (REL12) and a browser `Run all` (REL2) |
| 2026-10-29 | same | same, fresh VM | Scripted DAT20 refusal: `USE_BYOD = True`, `BYOD_PATH = '/etc/hostname'` (set by `--set` on a copy; the run copy differs from the blob in exactly those 2 source lines), and the run copy cut right after the refusing cell `gliner_ner-19`, dropping 16 cells (7 code cells), which reproduces `Run all` stopping at the first error | 127.8 s | **Refused as designed** (`verdict` `PASS`) — 9/9 code cells of the cut copy in order (`exec.log`); the 8 earlier code cells completed without an error; the refusing cell printed exactly one `Refused:` line, with no traceback: `Refused: hostname: ValueError: BYOD expects a .json file (one JSON array of records) or a .jsonl file (one record per line), got 'hostname'; each record is {id: str, tokenized_text (or tokens): [str, ...], ner: [[start_token, end_token, label], ...]} with token indices counted from 0 and an inclusive end. Convert the file (for example from CSV) and supply it again (the earlier results of this session and their outputs/ files were removed).` (the suite recorded the halting error as `IsolatedCellRefusal`). `verdict` `PASS`, input unchanged, VM released. Cut copy `run_copy.ipynb` SHA-256 `6f841e6ac7d59578096abbde7ff6a5408274620792ba681b74980bbbf66f2fe5` (Git blob `80d19fea`), equal to the summary's `run_copy_sha256`. This run says nothing about the 16 cut cells, which did not run in it. Evidence `docs/verification/2026-10-29-colab-t4-refusal/`, SHA-256 captured → committed: `gliner_ner_colab_e6b23f8_colab-cli-t4_refusal.ipynb` `acfa0fb8a4ca46a8a2d9ea29371715f7949bc443aa525b43c4f5903c1309544b` → unchanged (no local path); `exec.log` `10d40df2aedc2a6c2c693d52c47ab0a2abd2e389c5cb008f682cc250cb0601a1` → `036b0753a11477d1b69d55a06fc1dfff419b003c03bab700b0640531a66b4b67` (2 local-path replacements); `run_summary.json` `42454974fcae60c80192644178949e92e6274c839095d8661ccf715d03f30c6d` → unchanged (no local path); `run_copy.ipynb` `6f841e6ac7d59578096abbde7ff6a5408274620792ba681b74980bbbf66f2fe5` → unchanged (no local path) |
| 2026-12-08 | `541ab6a3fb806b4fb3305a76f8f142ecf73c4c65` (branch `deps/transformers-5.20.2`, unpushed; transformers 5.20.2 / huggingface-hub 1.32.0 / gliner 0.2.30 lock) / blob `15b79e75d96d724961cd557b0a2f9f94b559de39` | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-gliner-541ab6a-3524`), via the workspace `colab-cli-serial-test-suite` (not a browser Run all); the branch was unpushed, so the suite was fed the committed bytes from `git cat-file` and its Git-blob check passed | Default sample path, every form field at its default; no DAT20 refusal run of this blob | 170.5 s | **One pass, no restart, 0 errors**; 16/16 code cells; every evaluation metric equals the 2026-11-02 run of `7c472ce8`; training losses and inference scores differ (see the record below) |

The 2026-09-17 record ran the previous notebook version; the notebook was regenerated afterwards (review PR #10: uv
isolated environment, guided layer, BYOD and reload fixes). The 2026-10-04 record covers blob `87a15e765580` and is history (REL14); the 2026-10-25 record covers blob `ee9317cc` (PR #11, safetensors adapter format 2.0).

### Hosted Colab T4 run of blob `15b79e75` (2026-12-08, transformers 5.20.2)

This run executed `541ab6a3fb806b4fb3305a76f8f142ecf73c4c65` (branch `deps/transformers-5.20.2`, unpushed; the transformers 5.20.2 / huggingface-hub 1.32.0 / gliner 0.2.30 / tokenizers 0.23.3 / safetensors 0.8.0 lock), notebook `tutorials/gliner_ner_colab.ipynb` blob `15b79e75d96d724961cd557b0a2f9f94b559de39`, with the Colab CLI 0.8.0 (`colab exec -f`) on a fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite`: sequential CLI execution, not a browser `Run all`. The branch was unpushed, so the suite was fed the committed bytes from `git cat-file`, and its Git-blob check passed. `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of the executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-12-08 03:09:41 UTC start). Default settings, no overrides; session `suite-gliner-541ab6a-3524`; wall 170.5 s (`wall_s`); `code_cells` 16, all logged in order by `exec.log` (`executed_cells` 13: the cells that printed output); 0 errors. Isolated Python 3.12.12, 63 locked packages; `torch` 2.14.0+cu130, `transformers` 5.20.2, `gliner` 0.2.30, `cuda:0`. No DAT20 refusal run was made on this blob. Retained evidence: [`verification/2026-12-08-colab-t4/`](verification/2026-12-08-colab-t4/).

**Compared with the 2026-11-02 default run of `7c472ce8`** (transformers 4.57.6, gliner 0.2.29), by `difflib` over every printed line with times, progress-bar states and paths normalised (66 lines then, 65 now). Equal: the four refusal probes, 3 + 4 snapshot files verified, the parameter split (11,418,112 trainable / 277,531,392 frozen), the baseline micro F1 0.6857, the adapted micro F1 0.9189 and macro F1 0.9188, `per_label_f1_delta` (disease 0.0, chemical_drug 0.1429, gene_protein 0.7009), validation micro F1 0.9189 after epochs 2 and 3, and reload parity (26 of 26 adapter tensors and 7 of 7 sentences identical). Different:

- `locked_packages` 50 → 63; in the `NOTEBOOK_SOURCE` line, `repository_revision` `5dd38fd` → `d03fc1f`, `transformers` 4.57.6 → 5.20.2 and `gliner` 0.2.29 → 0.2.30 (the lock change).
- Training trajectory: epoch losses 10.5865 / 8.6156 / 5.5697 → 10.7478 / 9.5520 / 6.8790 (`epoch1_loss` 10.586455 → 10.747805, in the experiment log and its table) and epoch-1 validation micro F1 0.8649 → 0.8108. These lines also differed between the 2026-10-29 and 2026-11-02 runs under one lock (epoch-1 loss 11.2028 → 10.5865, validation micro F1 0.8571 → 0.8649), with the same final metrics.
- Inference scores on the new sentence: Pembrolizumab 0.9967 → 0.9899, PDCD1 0.9739 → 0.9632, metastatic melanoma 0.9979 → 0.9888; the same three entities and labels.
- `load_warnings` holds no entry (4.57.6 captured one SentencePiece byte-fallback `UserWarning`), and the "Asking to truncate to max_length but no maximum length is provided" line (twice in the 2026-11-02 run) is no longer printed.
- New under transformers 5.20.2 / huggingface-hub 1.32.0: the Hub's unauthenticated-request warning, and a `[transformers] ` prefix on the `fix_mistral_regex` tokenizer log line (printed twice in both runs).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebook was checked against its `run_summary.json` before any edit.

| File (under `docs/verification/2026-12-08-colab-t4/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `gliner_ner_colab_541ab6a_colab-cli-t4_default.ipynb` | `5ebe9987701d4426fc0d6d4905877e5d5543c86d1d7866c79e3f373202414395` | `5ebe9987701d4426fc0d6d4905877e5d5543c86d1d7866c79e3f373202414395` (unchanged, no local path) |
| `exec.log` | `f51b90dc55fe8dd9dacf7dc0726fcbe273922c3481d0ae085d930edad9b307ca` | `25848c098b7a32bc4610b5bcdf1c1b1ceeb9a91ea614ce3625d6baf04ec3305a` (2 local-path replacements) |
| `run_summary.json` | `2f72cf15277f0e9e76c9116781ef1beca8a38890c7fd598b24711e8cef95acb0` | `2f72cf15277f0e9e76c9116781ef1beca8a38890c7fd598b24711e8cef95acb0` (unchanged, no local path) |

Not exercised by this run: the DAT20 refusal, an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; this run closes none of them.

### Hosted Colab T4 runs of blob `7c472ce8` (2026-11-02)

These runs executed `main` at `54e23480f1e02eae2c150cd86d2ff17e4c786bcf`, notebook `tutorials/gliner_ner_colab.ipynb` blob `7c472ce8ef0be49c1b7bd4a34d7eead3ef682d14`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-02 20:34:54 UTC start). Default settings, no overrides; session `suite-gliner-54e2348-3524`; wall 134.8 s (`wall_s`); `code_cells` 16, all logged in order by `exec.log` (`executed_cells` 13: the cells that printed output); 0 errors. Retained evidence: [`verification/2026-11-02-colab-t4/`](verification/2026-11-02-colab-t4/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'probe': 'duplicate id', 'rejected': "record[1] duplicates id 'same'"}
{'probe': 'span past the last token', 'rejected': 'record[0] span[0] end index 99 out of bounds for 9 tokens'}
{'probe': 'span written as an object', 'rejected': 'record[0] span[0] must be a list [start_token, end_token, label] (inclusive end, e.g. [0, 1, "person"]), got dict {\'start\': 0, \'end\': 0, \'label\': \'dis'}
{'probe': 'too few records to split', 'rejected': 'the validation split would hold 1 records (train 4, validation 1 of 5 at val_fraction=0.25); each split needs at least 4. Supply at least 14 records a'}
{'trainable_parameters': 11418112, 'frozen_parameters': 277531392}
{'trainable_modules': {'model.prompt_rep_layer': 2099712, 'model.rnn': 1576960, 'model.span_rep_layer': 7347712, 'model.token_rep_layer': 393728}, 'frozen_modules': {'model.token_rep_layer': 277531392}}
{'per_label_f1_delta': {'disease': 0.0, 'chemical_drug': 0.1429, 'gene_protein': 0.7009}}
{'reload_parity': {'adapter_tensors': {'tensors_compared': 26, 'tensors_identical': 26, 'differing': []}, 'sentences_compared': 7, 'sentences_identical': 7}}
```

**Refused as designed** (DAT20 refusal record, 2026-11-02 20:38:06 UTC start, blob `7c472ce8`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/etc/hostname'`. The suite cut the run copy right after the refusing cell `gliner_ner-19`, dropping 16 cells (7 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `489523c06d25dc28715c723879209000be56be865c0ec6034abfba1d109b71a4` (Git blob `86bbcddc`), equal to the summary's `run_copy_sha256`. Its 9 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: hostname: ValueError: BYOD expects a .json file (one JSON array of records) or a .jsonl file (one record per line), got 'hostname'; each record is {id: str, tokenized_text (or tokens): [str, ...], ner: [[start_token, end_token, label], ...]} with token indices counted from 0 and an inclusive end. Convert the file (for example from CSV) and supply it again (the earlier results of this session and their outputs/ files were removed).
```

This run says nothing about the 16 cut cells, which did not run in it. Session `suite-gliner-54e2348-3524`, wall 144.4 s. Retained evidence: [`verification/2026-11-02-colab-t4-refusal/`](verification/2026-11-02-colab-t4-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/verification/2026-11-02-colab-t4/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `gliner_ner_colab_54e2348_colab-cli-t4_default.ipynb` | `44922cc27430ccafb190e656e2cc608fd03360653134ae28712358ed7c889fe6` | `44922cc27430ccafb190e656e2cc608fd03360653134ae28712358ed7c889fe6` (unchanged, no local path) |
| `exec.log` | `4f99c43e867d5657df6d32f2cb09d6e973b4fba34d64b1e46c7b8f639c769b39` | `d62e812685f2d0e9be4e174c8fe5f06dd721f2c0d218ae859a9c93d420fe9714` (2 local-path replacements) |
| `run_summary.json` | `a9139380bad37ec3d43ba640ce2c43deadd4d1747a127d26b771dc809a91513f` | `a9139380bad37ec3d43ba640ce2c43deadd4d1747a127d26b771dc809a91513f` (unchanged, no local path) |

| File (under `docs/verification/2026-11-02-colab-t4-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `gliner_ner_colab_54e2348_colab-cli-t4_refusal.ipynb` | `e33f2b5528a1d94d86779fae31ce7f0127bb464d5e09371bd03bfd04c773df16` | `e33f2b5528a1d94d86779fae31ce7f0127bb464d5e09371bd03bfd04c773df16` (unchanged, no local path) |
| `exec.log` | `19c826b351fab67323b224f1a6fbecca2d110709f7692b6d443b769c8991af92` | `05b4971459df04bf68eb40bfcbf76bee5c542613b9b27a7c7fe1b4b98d851288` (2 local-path replacements) |
| `run_summary.json` | `1312296e2d09ac278f22f142c3275af1f256b8ca65be3fad95c9b47198346112` | `1312296e2d09ac278f22f142c3275af1f256b8ca65be3fad95c9b47198346112` (unchanged, no local path) |
| `run_copy.ipynb` | `489523c06d25dc28715c723879209000be56be865c0ec6034abfba1d109b71a4` | `489523c06d25dc28715c723879209000be56be865c0ec6034abfba1d109b71a4` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### 2026-10-25 — Colab CLI, fresh Colab Tesla T4, blob `ee9317cc7bbf`

- **Commit / notebook blob:** `999aa42b692b1b3396025e933e7b70f2fd43a813` (main, the merge of PR #11) / `ee9317cc7bbfcff52e822d3d0c5d3361dfaf7967`
  (fetched byte-exact at the commit and Git-blob verified before the session; `run_summary.json` records
  `input_unchanged` true, `verdict` `PASS`, `exec_exit_code` 0, `stop_verified` true, no overrides).
- **Executor:** Colab CLI sequential execution (`colab exec -f`) on a fresh Colab VM, Tesla T4, session released afterwards.
  Not a browser **Run all**: forms were not rendered, no upload dialog was answered, and the CLI records no execution
  counts; order is evidenced by `exec.log` (`Executing cell 1/16` … `16/16`).
- **Path:** default settings only (`USE_BYOD = False`, `SEED = 42`, `EPOCHS = 3`, `LEARNING_RATE = 5e-5`,
  `BATCH_SIZE = 4`, `VAL_FRACTION = 0.25`).
- **Outcome:** one pass, no restart, 0 error outputs; 16/16 code cells (13 print output; cells 4–6, the carried modules,
  print nothing by design). Wall time 131.0 s.
- **Runtime (Section 1):** isolated Python 3.12.12 (kernel 3.13.16), 50 locked packages, setup 58 s; `torch`
  2.14.0+cu130, `transformers` 4.57.6, `gliner` 0.2.29, CUDA available, device `cuda:0`;
  `NOTEBOOK_SOURCE.repository_revision` `d13dfb0`, generator `build_notebook.py/2.1`.
- **Sections 3–4:** 3 GLiNER files and 4 encoder files fetched and verified; 24 records split 18 / 6, no label missing
  from validation, four rejected probes.
- **Section 5 baseline:** micro F1 0.6857 (P 0.7059, R 0.6667), macro F1 0.6375.
- **Section 6:** 11,418,112 trainable / 277,531,392 frozen parameters; "Adaptation completed in 1.7 s"; epochs loss
  11.2028 / 9.7951 / 5.6869, validation micro F1 0.8571 / 0.9189 / 0.9189.
- **Section 7 adapted:** micro F1 0.9189 (P 0.8947, R 0.9444), macro F1 0.9188; deltas +0.2332 micro, +0.2813 macro
  (`gene_protein` +0.7009, `chemical_drug` +0.1429, `disease` 0.0).
- **Safetensors adapter save and reload (first hosted exercise of this path; CI has no torch):** the run printed
  `Saved adapter artifact: outputs/gliner_ner_adapter.safetensors (43.56 MB, 26 tensors)`, then
  `{'reload_parity': {'adapter_tensors': {'tensors_compared': 26, 'tensors_identical': 26, 'differing': []}, 'sentences_compared': 7, 'sentences_identical': 7}}`
  and `Parity verification passed: the reloaded artifact has identical adapter tensors and identical predictions.`
  Section 10 listed `gliner_ner_adapter.safetensors (44609.8 KB)`, `gliner_ner_entities.csv`,
  `gliner_ner_evaluation_report.json` and `gliner_ner_result.json`.
- **Sections 8, 11:** 3 entities on the sample sentence (`chemical_drug` 0.9959, `gene_protein` 0.9648, `disease` 0.9950),
  all contract checks `True`; one row in the run table.
- **Differences from the 2026-10-04 run (blob `87a15e765580`):** the adapter file is `gliner_ner_adapter.safetensors`
  (43.56 MB) where it was `gliner_ner_adapter.pt` (43.57 MB), 26 tensors both times; the training history differs
  (losses 11.3457 / 8.9581 / 6.8758 and validation micro F1 0.8108 / 0.9189 / 0.9189 then); kernel Python 3.13.15 then;
  setup 48 s and wall 142.8 s then; carried revision `04b30e6` then. Baseline and adapted metrics, deltas, the sample
  entities and the reload parity counts are the same.
- **Evidence files** (`docs/verification/2026-10-25-colab-t4/`; local paths redacted byte-wise to `<local-run-dir>`; the
  executed notebook's SHA-256 equals the summary's `executed_sha256`):

| File (under `docs/verification/2026-10-25-colab-t4/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `gliner_ner_colab_999aa42_colab-cli-t4_default.ipynb` | `1f6deb1e55a177d93de913a109f5febe5d403d14e18b2d14c96a9441072ad4c1` | `1f6deb1e55a177d93de913a109f5febe5d403d14e18b2d14c96a9441072ad4c1` (unchanged, no local path) |
| `gliner_ner_colab_999aa42_colab-cli-t4_default_exec.log` | `715af6b1ba9b3dfb449e803be09f92a394b3bdb9e7a26508bb702745003e2017` | `20e14aca7d41f3752222c5adec8a8431c6f9547553f0fb1c87861c30ff9f7ffb` (2 local-path replacements) |
| `gliner_ner_colab_999aa42_colab-cli-t4_default_run_summary.json` | `ce2b98e58bdf84b0aace1ec20fb9e39911d7b84388e0385ae538f02117a0d4b2` | `ce2b98e58bdf84b0aace1ec20fb9e39911d7b84388e0385ae538f02117a0d4b2` (unchanged, no local path) |

- **Not exercised:** the BYOD positive and negative runs (procedure step 6), the Colab upload dialog, the optional
  guided activities (Section 11 one-epoch row), and a browser **Run all**.

### 2026-10-04 — Colab CLI, fresh Colab Tesla T4, blob `87a15e765580` (history, REL14)

- **Commit / notebook blob:** `fe3d5ba6dad24691471ebd1fd2b38f4931b417d0` / `87a15e765580cf8c7d65d6bbe0f2604a42953c0d`
  (fetched byte-exact from `raw.githubusercontent.com` at the commit; blob checked before the VM was allocated).
- **Executor:** Colab CLI 0.7.4 sequential execution (`colab exec -f`) on a fresh Colab VM, Tesla T4: every code cell
  in order in one kernel. Not a browser **Run all**: forms were not rendered, no upload dialog was answered, and the
  CLI records no execution counts — order is evidenced by `exec.log` (`Executing cell 1/16` … `16/16`).
- **Path:** default settings only (`USE_BYOD = False`, `SEED = 42`, `EPOCHS = 3`, `LEARNING_RATE = 5e-5`,
  `BATCH_SIZE = 4`, `VAL_FRACTION = 0.25`); clean VM: no cache, no `dimer_isolated_env/`, no pre-staged weights.
- **Outcome:** one pass, no restart, 0 error outputs; 16/16 code cells (cells 4–6, the carried modules, print
  nothing by design). Wall time 142.8 s (CLI session, including the uv install and the model download).
- **Runtime (Section 1):** isolated Python 3.12.12 (kernel 3.13.15), 50 locked packages, setup 48 s; `torch`
  2.14.0+cu130, `transformers` 4.57.6, `gliner` 0.2.29, CUDA available, device `cuda:0`;
  `NOTEBOOK_SOURCE.repository_revision` `04b30e6` equals `metadata.dimer.generated_from.revision`.
- **Sections 3–4:** 3 GLiNER files and 4 encoder files fetched and verified; 24 records split 18 / 6, no label missing
  from validation, four rejected probes.
- **Section 5 baseline:** micro F1 0.6857 (P 0.7059, R 0.6667), macro F1 0.6375.
- **Section 6:** 11,418,112 trainable / 277,531,392 frozen parameters; epochs loss 11.3457 / 8.9581 / 6.8758,
  validation micro F1 0.8108 / 0.9189 / 0.9189. The CPU check quoted in the guided answers gave 11.28 / 8.02 / 6.26
  and 0.8108 / 0.8649 / 0.9189; the T4 history differs (likely GPU versus CPU arithmetic; not investigated), the final metrics do not.
- **Section 7 adapted:** micro F1 0.9189 (P 0.8947, R 0.9444), macro F1 0.9188; deltas +0.2332 micro, +0.2813 macro
  (`gene_protein` +0.7009, `chemical_drug` +0.1429, `disease` 0.0).
- **Sections 8–11:** 3 entities on the sample sentence, all contract checks `True`; adapter 26 tensors (43.57 MB),
  reload parity 26/26 tensors and 7/7 sentences identical; the four `outputs/` files listed; one row in the run table.
- **Evidence files** (`docs/verification/2026-10-03-colab-t4/`, SHA-256):
  - `gliner_ner_colab_fe3d5ba_colab-cli-t4_output.ipynb` `5e7f88c960e3ba5d9cb4c88df74d4b779c114b1348761bc8355fd36b185d655e`
  - `run_summary.json` `21f7582edd8758de849253bbcbc0ce39b85518d93179e447e65eaa5e5cf20903`
  - `exec.log` `c2471e66697c4002c98aefdb2181ccc50759883dada8b440d70d4453a5d0c6e9`
- **Not exercised:** the BYOD positive and negative runs (procedure step 6), the Colab upload dialog, the optional
  guided activities (Section 11 one-epoch row), and a browser **Run all**.

## Current status

**Candidate.** The current blob is `15b79e75` (branch `deps/transformers-5.20.2` at `541ab6a`, the transformers 5.20.2 / huggingface-hub 1.32.0 / gliner 0.2.30 lock; not yet on `main`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 16 code cells, exit 0, 0 errors, 170.5 s); every evaluation metric equals the 2026-11-02 run of `7c472ce8` under transformers 4.57.6, while the training losses and the inference scores differ in the second or later decimal (listed in "Recorded executions"). No DAT20 refusal run was made on this blob. The hosted runs of earlier blobs, including `7c472ce8`, are history for it (REL14). REL12 (a hosted BYOD run in which one representative input is accepted through the downstream stages and one incompatible input is refused) and REL2 (a browser run of the interactive journeys: forms and the BYOD upload dialog) stay open for this blob.

**Previous blob (2026-11-02; history, REL14).** The blob `7c472ce8` (the current blob on 2026-11-02, `main` at `54e2348`, after the 2026-11 lock upgrades; history since the transformers 5.20.2 lock) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-02; 16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-02; `USE_BYOD=True;BYOD_PATH=/etc/hostname`: exactly one `Refused:` line at cell `gliner_ner-19`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `fffcf3fd`, are history for it (REL14). REL12 (a hosted BYOD run in which one representative input is accepted through the downstream stages and one incompatible input is refused) and REL2 (a browser run of the interactive journeys: forms and the BYOD upload dialog) stay open for this blob.

**History (REL14).** Static checks pass. Blob `ee9317cc7bbfcff52e822d3d0c5d3361dfaf7967` (main `999aa42`, safetensors
adapter format 2.0) completed one hosted pass with no restart and no errors on a fresh Colab Tesla T4 (Colab CLI
sequential execution, 2026-10-25), covering the default path including the safetensors save and reload. Remaining gates then: **REL12** (a hosted BYOD run in which one representative input is accepted through the downstream stages and one incompatible input is refused) and **REL2** (a browser run of the interactive journeys: forms and the BYOD upload dialog).
The 2026-10-04 run of blob `87a15e765580` and the 2026-09-17 Kaggle run are history (REL14).

The blob `fffcf3fd` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (code commit `df85f4e`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); its default path (16/16 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc/hostname'`: exactly one `Refused:` line at cell `gliner_ner-19`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 on 2026-10-29 (Colab CLI sequential execution, not a browser `Run all`; see `docs/release-verification.md`, "Recorded executions"). The remaining gates then were REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser `Run all`). The hosted runs of earlier blobs, including `ee9317cc7bbf`, are history for it (REL14).
