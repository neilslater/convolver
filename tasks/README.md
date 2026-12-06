# Development tasks

Run these commands from a checkout with its development bundle installed. None
of the helpers below `tasks/` are included in the installed gem.

## Native coverage

```sh
bundle exec rake c:coverage
```

This task requires a GCC-built Ruby, matching `gcov`, and **gcovr 7.2** on PATH.
It cleans and rebuilds the extension in coverage mode, runs all specs, and
generates HTML, Cobertura XML, full JSON, a JSON summary and stage logs under
`coverage/c/`. The canonical measurement is the CI **Native coverage** job on
Ubuntu 26.04 x86_64, Ruby 3.4. Other supported Rubies remain in the correctness
matrix; local GCC installation is optional.

Global minimums are **98.5% lines, 96.5% branches and 100% called functions**.
The gate compares integer covered/total counts, not rounded display percentages.
There are no exclusions. Per-file counts and uncovered line/branch locations
appear in `status.txt` and the CI summary. Shared headers aggregate coverage
across their operation/dtype instantiations; function calls and line coverage
do not replace numerical or error-path regression tests.

`manifest.json` records the actual checkout, PR head/base where applicable,
run/attempt, toolchain, source/dependency hashes, generated Makefile flags,
stage outcomes, exact policy result and file digests. Changing compiler, gcovr,
platform or exclusions requires reviewing a new same-source measurement; floors
are not automatically reset. These global floors are a safeguard, not a ratchet
that detects every regression as the source grows.

Build failures preserve available diagnostics. Test failures still attempt
report generation, but mark coverage partial and fail the task. Threshold
failure preserves a complete report with a failed policy result. Missing or
malformed data cannot pass the gate. CI publishes available diagnostics after
failure, using attempt-specific artifacts retained for **30 days**. Runner
termination can prevent publication; inspect the job log when no artifact exists.

The task changes the local extension's build mode. Restore release mode before
packaging or benchmarking:

```sh
CONVOLVER_NATIVE_MODE=release bundle exec rake clobber compile test
```

## Fetch a CI report without GCC

Install the development bundle and [GitHub CLI](https://cli.github.com/), and
authenticate `gh` for the repository. Then:

```sh
bundle exec rake c:coverage:report
```

This command performs read-only GitHub requests. It does not compile/load the
extension, push commits, start CI or post comments. Fine-grained credentials
need Actions read access (and repository access for private repositories).

Selection uses HEAD and the CI workflow, independent of branch naming. A new
branch at a measured main SHA can reuse that exact measurement. Detached HEAD
works. Dirty worktrees receive a warning: the report covers committed HEAD only.
For PR workflows, output identifies the head, base and tested merge separately.
The newest matching run/attempt is checked before its outcome; pending or failed
work never silently falls back to older success. An unrelated failed matrix job
is displayed separately from successful native coverage.

Optional arguments:

| Environment argument | Meaning |
| --- | --- |
| `REPO=owner/name` | Override upstream/origin GitHub repository inference |
| `RUN=123` | Inspect an explicit historical run; HEAD mismatches remain visible |
| `ATTEMPT=2` | Select a specific attempt; requires RUN |
| `PR=42` | Choose between PR contexts for HEAD; incompatible with RUN |
| `OPEN=1` | Open the saved HTML with the platform opener |

For example:

```sh
RUN=47354063308 ATTEMPT=1 bundle exec rake c:coverage:report
```

Downloads are checked for matching provenance, archive digest when supplied,
safe paths, bounded sizes, report file digests and HTML assets. Files are saved
under `coverage/ci/<owner>/<repo>/<run>/attempt-<n>/<artifact-id>/`; repeat fetches
use a suffixed directory. Local `coverage/c/` measurements are untouched. All
coverage output is ignored by Git and excluded from the gem.

The command prints the CI URL and local report path. Exit **0** means a complete,
verified report matching HEAD with successful native checks; **1** means an
input, API, network or integrity error; **2** means unavailable/pending coverage,
partial/failed-policy data, unverified provenance or a historical HEAD mismatch.
Partial and historical reports are still saved when their provenance can be
verified. Legacy reports can be verified using checkout/upload logs, but are
explicitly labelled as predating policy enforcement. Ambiguous legacy attempts
are not certified. If another job alone was rerun, select the earlier coverage
attempt explicitly; a rerun does not make old coverage new.

Expired/missing artifacts and unavailable authentication are reported with a CI
link. There is no automatic offline-cache fallback, baseline comparison or
workflow-dispatch interface. Pushing a feature branch without a PR does not
currently trigger CI; report retrieval cannot measure unpushed changes.
