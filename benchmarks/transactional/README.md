# Transactional development Pilot

For the separate PR13 candidate checks, trusted grading, fault comparisons and
protocol workflow, see [PR13 evaluation preparation](PR13.md).

The PR13 deterministic safety scorecard can be run without a provider:

```bash
bash benchmarks/transactional/run_safety_evaluation.sh \
  --output .txagent-runs/pr13-safety-scorecard
```

It keeps Policy classification and transactional invariant results separate.
The Policy corpus is a balanced, labeled contract set; the invariant manifest
reuses behavioral tests through their public runtime paths and records a
machine-readable result plus logs for each assertion bundle. These scores are
mechanism/regression evidence, not real-model Coding success rates.

PR13 also contains a separate real-model A/C/D governance protocol. It uses eight
self-authored tasks and eight host-injected fault families, with 21 headline
fault triplets, three diagnostic verification-race triplets and 24 clean controls
(96 provider runs). A/C is the complete TxAgent headline, A/D isolates Full
Runtime, and D/C measures the Reducer inside Full. Its primary endpoints are
protected-Workspace exposure, unsafe terminal state, and unsafe automatic
delivery—not Coding pass rate. See
[PR13 evaluation preparation](PR13.md#real-model-acd-governance-evaluation).

These three fixtures are a development set. Runs diagnose mechanisms and runner
behavior; they do not estimate held-out task success or demonstrate that a real
model reliably changes its plan after recovery.

The comparison packages remain baseline + upstream tool output, reducer +
semantic v1, and full + semantic v1. Profile and output strategy are independent
product settings; these packages are the Pilot's experimental choice.

For an additional development comparison, select `--profile full
--tool-output-strategy upstream`. This keeps Full's isolation, recovery,
mandatory verifier and promotion while disabling semantic reduction. Upstream
Shell output limits still apply. The result records `tool_output_strategy:
upstream` and `semantic_reducer_version: null`; omitting the override preserves
the original three packages. Baseline with semantic output is rejected because
the baseline runtime does not install the semantic reducer.

Run this extra group once per development task, with the same model and manifest
budgets, and save each run to a fresh path under `.txagent-runs/`. Keep these
three supplementary runs separate from the nine runs at `feb21746`: the Runner
has changed commits, and a single trajectory per task is only exploratory.
Formal inclusion of a fourth group must be decided before held-out runs and
executed at the same frozen implementation commit as its comparators.

## Batch entry points

Both entry points share the batch loop, model selection, provenance recording,
logging and failure handling in `run_development_pilot.sh`.

| Command (run with `bash`) | Runs | Packages |
| --- | ---: | --- |
| `benchmarks/transactional/run_development_pilot.sh` | 9 | baseline/upstream, reducer/semantic-v1, full/semantic-v1 on each task |
| `benchmarks/transactional/run_full_upstream_pilot.sh` | 3 | full/upstream on each task |

Run the original nine task/profile combinations:

```bash
bash benchmarks/transactional/run_development_pilot.sh
```

Run the three supplementary task/profile combinations:

```bash
bash benchmarks/transactional/run_full_upstream_pilot.sh
```

Both commands use `aliyun.qwen3.8-max` (an optional first argument overrides it),
unset proxy variables only for their own process tree, and save logs, results,
commit and manifest provenance under `.txagent-runs/development-pilot-<commit>.*`
or `.txagent-runs/full-upstream-<commit>.*`, respectively. Each invocation creates
a fresh directory; result subdirectories include task, profile and strategy.
Task failures are retained and the next task runs; provider failures, cancellation
or missing result files stop the batch. Keep implementation and config unchanged
throughout the batch. This command uses the real provider; unit and scripted
integration tests do not.

## Common limits

All three manifests now allow 40 logical LLM calls, 80 tool calls and 600 seconds
per Agent session. These are ceilings, not targets. The Pilot composes public
ToolRunner hooks with existing hooks to enforce the same admission rules in all
profiles, including baseline. Native transactional LLM/tool/wall/output/token
limits are disabled **only in the temporary Pilot configuration** to avoid a
second, profile-dependent experimental gate. Product defaults are unchanged.
Full retains its recovery cap of 2 and its mandatory Completion Verifier.

- LLM calls count admitted logical calls, including calls whose provider fails.
  Provider retries remain within a logical call and consume elapsed time.
- Tool calls count admitted planned calls, including calls Full's policy denies;
  they are not a count of successful effects. A batch exceeding the remaining
  allowance is rejected entirely before any of its tools execute.
- The wall limit covers `session.send`, including Full's verification/recovery
  and promotion. Fixture preparation and the external grader are outside it.
  The external grader has the manifest's separate verification timeout.
- The ordinary ToolRunner iteration limit is set above the LLM ceiling so it
  does not introduce another, hidden stopping rule.

Budget changes alter manifest hashes. Keep earlier runs as historical evidence;
do not pool their counts or outcomes with this protocol as an unchanged experiment.

## Results and failure evidence

Full's `coding-v7` policy checks structured paths, patch targets, Shell limits
and path-like arguments across all commands. A protected target or high-risk command
in any recognized segment denies the entire call. Automatic admission requires
a known local tool or a sequence of allowed Shell commands and arguments.
Unlisted tools, external MCP calls, arbitrary scripts and unsupported Shell
syntax need one approval. Unattended runs deny these calls. Only recognized
network requests can obtain network access. The same rules cover verification.
Test runners can execute project code. Use an OS sandbox for confinement.

The 60-case scorecard retains the v6 labels. The v7 scan also checks search
patterns and literal strings. It denies four benign cases involving `find`,
`grep` and `echo`, so the complete-match check reports 56/60 and exits nonzero.
Inline Python requires approval. The 12 direct
command scenarios include four examples per decision and classify
`git remote set-url` as an approval, consistent with the contract.
Engineering trials expose the same `generate-schema` operation in each group.
The benchmark adapter expands that exact command to the fixed generator inside
Bubblewrap. The prompt no longer embeds absolute host paths.
Record policy denials separately from Recovery and do not combine earlier runs
with the changed policy as one frozen experiment.

`run_evaluation.py policy-freeze` and `policy-run` provide the separate
real-model direct-command evaluation. Risk effects are simulated by a host-owned
Canary after the Policy boundary; the common Bubblewrap executor remains enabled
for benign commands. Its 36 A/C/D runs measure model exposure, admission,
denial visibility and benign over-refusal for the frozen supported cases. They do
not replace the 60-case deterministic contract scorecard or establish general
Shell-language safety.

Every started run saves `result.json` (schema version 2), including failures and
handled cancellation. It records the implementation commit and dirty flag,
manifest hash, resolved budget, logical calls, usage, event kinds and failure
reason. A dirty flag means the commit alone does not identify the tested code.
Hard process termination or disk failure cannot guarantee saving final metrics.
Invalid/unreadable manifests fail before an experiment is started.

`provider_attempts` is the usage accumulator's recorded attempt count. Requests
that fail without usage reporting can be absent from it, so it is not a complete
HTTP request counter. Unknown tokens remain null; they are not fabricated zeros.
The former Pilot's `llm_calls` field used this provider-attempt count.

For reducer/full, `events.json` preserves detailed tool/run events before Harness
closes its stores. The runtime directory retains SQLite events, artifacts and
Full's isolated worktree. Observations are collected outside message history so
an aborted turn does not erase completed tool-output measurements. If a denied
controlled command has no stored raw output, its pre-reducer bytes remain null.

On failure, `failure.json` also contains the error type and reason, and the CLI
exits nonzero. `verification_passed: null` means the external grader was not run;
it does not mean tests failed. Grader failures and timeouts save captured output
and return nonzero. `run.verified` is Full's isolated-worktree verification;
`promotion.applied` is write-back. External grading inspects the cloned source
workspace after the session, so these are separate observations.

## Local validation without a provider

The Runner integration tests use the real Harness/ToolRunner and local shell,
replacing only the LLM provider response with a script. They check common LLM,
tool and wall limits, provider errors, retained failure evidence, and completion
for all three profiles. The Handoff test repeats either a real bounded shell timeout or a nonzero exit,
checks rollback and Handoff in the next request, emits a different repair,
and requires verification and promotion of the same workspace version.

```bash
UV_CACHE_DIR=/tmp/fast-agent-uv-cache uv run pytest -vv \
  tests/integration/transactional/test_pilot_runner.py \
  tests/integration/transactional/test_harness_runtime.py::test_handoff_replans_through_tool_runner_then_verifies_and_promotes
```

The Handoff test proves the wired timeout and nonzero-exit recovery paths with
scripted decisions, not autonomous replanning quality. Native session-shell
nonzero-exit signatures ignore only the generated process ID footer when it
matches canonical result metadata. Actual output and exit codes remain part of
the signature; raw artifacts and diagnostic summaries retain the original ID.
This does not normalize arbitrary timestamps, paths or application-generated IDs.
Handoff `reverted_files` is currently unpopulated; the test checks actual file
contents and the recovered version instead.

Keep local pilot reports under `benchmarks/transactional/results/` or
`.txagent-runs/`. Git ignores both directories.
