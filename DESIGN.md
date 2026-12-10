# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Table Q (legal orders) | Saved | It is what was learned. JSON writes the shortest text that reads back as the same float64, so no bit is lost. |
| `-inf` for orders that do not fit | Recomputed from `legal_mask` | It follows from the shop, and standard JSON has no infinity. |
| Visit count of each (stock, order) | Saved | The step size is `alpha / (1 + visits / half_life)`. Without the counts a resumed run would learn with steps that are too large. |
| Stock and day in the 100-day episode | Saved (`InventoryEnv.get_state`) | A run may stop mid-episode; the next reset must come on the right day. |
| State of the demand generator | Saved (`InventoryEnv.get_state`) | The next demand must be the one the uninterrupted run would have drawn. |
| State of the agent's generator | Saved | It is a second, separate stream, used for exploration. The state includes the half of a 64-bit draw that numpy keeps for the next small integer. |
| Days trained | Saved | `evaluate` reports it. On loading it is checked against the sum of the visit counts. |
| Fee, seed, alpha, half-life, epsilon | Saved | A resume must use the same values and reject different ones. |
| Discount factor, prices, demand distribution | Not saved; constants in the code | They are the same for every run. Changing them requires a new format version. |
| Policy, score, optimum, regret, table hash | Recomputed by `evaluate` | They follow from Q and the fee; a saved copy could disagree with the table. |

**Why not save only fee, seed and days, and replay?** Replaying costs all earlier days again: adding one day to
a 50,000-day run would take 50,001 steps instead of 1, and a learner resumed daily would do work that grows with
the square of its age. It is also fragile. Any change to the learning functions, the loop or numpy's
random methods would silently rebuild a *different* past, whereas a saved table stays what was learned. And it
only works in a simulator: real customers cannot be asked to repeat their demand.

## 2. Tools and storage

- **Checkpoint format: JSON with a format version and a SHA-256 checksum.** Alternative: `numpy.savez`. The table
  has 66 legal entries, so size does not matter, while the generator states are nested dictionaries with 128-bit
  integers, which JSON in Python stores directly and `.npz` does not without pickle. `pickle` itself was ruled
  out because loading an untrusted pickle can run code. The file is written under a temporary name and moved with
  `os.replace`, so a crash leaves the old checkpoint intact.
- **Command line library: `argparse`.** Alternative: `typer`. Three commands with range checks do not justify
  another dependency to pin, and `argparse` already prints errors on standard error with a non-zero exit code.
- **Test tool: `pytest`.** Alternative: `unittest`. The tests are mostly tables of cases (split points, bad
  arguments, damaged files), which `parametrize` states compactly, and `tmp_path` keeps checkpoint files out of
  the repository.
- **Dependency pinning: `uv` with `uv.lock`.** Alternative: `pip` with `requirements.txt`. The lock file also
  fixes indirect dependencies, with hashes, and uv installs the right Python (3.12, in `.python-version`).
- **CI: GitHub Actions.** Alternative: a local pre-commit hook. A hook runs on one machine and can be skipped;
  Actions starts from a clean machine on every push. `uv sync --locked` fails if the lock file is out of date.

## 3. Failure behaviour

In every case the exit code is non-zero, the message goes to standard error and `--out` is not written.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | Names the file and the system's reason | `test_missing_checkpoint` |
| Checkpoint empty, truncated or not JSON | Says it is damaged | `test_bad_checkpoint` |
| Checkpoint altered but still valid JSON | The checksum does not match: says it is damaged | `test_bad_checkpoint` |
| Other format version | Names the version found and the one it reads | `test_bad_checkpoint` |
| Argument missing | Names the argument | `test_missing_argument` |
| Argument out of range, including `nan` | Names the argument and the allowed range | `test_argument_out_of_range`, `test_compare_needs_two_seeds` |
| Resume with other settings | Names the setting and both values; the old file stays as it was | `test_resume_with_other_settings_leaves_the_file_alone` |
| `--out` in a directory that does not exist | Says so before training starts | `test_out_in_a_missing_directory` |

**Not handled: two sessions resuming and overwriting the same file at once.** Each write is atomic, so the file
is never corrupt, but the session that finishes last wins and the other's days are lost without a message.
Handling it would take a lock file held from load to save, or a check just before saving that the file still has
the checksum that was loaded.

## 4. AI-use declaration

Claude (Anthropic, model Claude Opus 5.5), used as a coding agent, produced this repository's work on top of
the template: the `shoplearn` package, including the three functions in `learners.py`, the tests, the CI
workflow, the dependency files, `README.md` and the text of this document. `lab08_core.py` is the supplied file,
unchanged. The outputs quoted in `README.md` were printed by this program.
