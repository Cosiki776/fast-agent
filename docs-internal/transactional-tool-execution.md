# Transactional Local Tool Execution

- Status: Accepted
- Date: 2026-07-30
- Baseline: `b8f1c32898ef`

## Context

### Tool admission in the full profile

The same policy checks local tools and fixed verification commands. It rejects
invalid limits, protected paths and recognized high-risk operations first.
For a Shell pipeline or command list, one such operation blocks the whole call.
Automatic admission requires every segment to match an allowed command form.
Examples include `git status`, `rg pattern src`, `pytest -q` and literal file
writes such as `printf ok > result.txt`. Inline Python, arbitrary scripts,
unrecognized tools and external MCP calls need single-use approval. Without an
approver the gate denies the call. Approval of an unlisted command does not
enable networking or disable the sandbox.

Path checks cover structured arguments and patch targets. For Shell calls,
the ZeroClaw-style scan checks path-like arguments in every segment, including
unlisted commands, attached options and redirection targets. It skips URLs
and leading environment assignments. Bare credential names and symlinks also
receive local checks. The scan can reject quoted patterns such as
`grep '../outside' README.md` because it cannot infer how a program uses a
string. The sandbox enforces process access. Effect classification still guides
workspace activation, checkpointing and recovery independently.

### Session workspace and explicit continuation

`transactional.checkpoint_enabled` defaults to `true`. Setting it to `false`
skips tool and completion-verification checkpoints. Repeated workspace-write
failures still produce a recovery handoff asking the model to inspect partial
changes and choose a different approach. Each handoff consumes the configured
`max_recovery_attempts` budget; exhaustion stops the Run. With checkpoints enabled,
the same budget governs rollback followed by replanning. Read-only and admission
errors retain their existing handling. Initial Snapshots, Worktrees, event storage,
and delivery checks are independent of this switch. Without a verification
checkpoint, a verification command that changes managed files cannot have those
changes automatically restored; successful verification with such changes is
rejected for delivery.

Full transactional sessions create a candidate Worktree on first admitted non-read
operation and reuse that directory across Runs. Each ordinary new user request
abandons any unfinished candidate, captures the current source Snapshot, and resets
the existing Worktree (including generated and ignored files) to that baseline.
The model receives a notice to read the new file state. Read-only sessions still
avoid creating a Worktree.

- `/tx-resume [instruction]` continues the retained candidate and conversation with
  the same baseline and Run ID. It resets execution budgets and repeated-failure
  tracking while preserving the event history.
- `/tx-force-apply` explicitly authorizes replacing managed source files with the
  retained candidate, including discarding concurrent source changes. A fresh
  source snapshot supports restoration if applying the candidate fails. This is a
  manual delivery override and does not invoke the model or rerun verification.
- `/tx-verify <command>` retains its existing verification retry behavior.
- `/tx-checkpoints` lists retained pre-tool checkpoints (ID, UTC time, tool name).
- `/tx-diff <id>` previews current Worktree -> checkpoint changes, without restoring.
  Text output is limited to 64 KiB; large/binary files get summaries. The saved Git
  index is restored too, but staged-only differences are not expanded in this preview.
- `/tx-rewind <id>` restores managed candidate files and the saved index via CAS,
  then remains `SUSPENDED`. Use `/tx-resume` to continue. Existing model history is
  retained with a notice to re-read files. Already promoted or abandoned tasks
  cannot be rewound; this does not undo delivery to the user's workspace.

The current Run retains ten recent tool checkpoints, plus checkpoints pinned by
automatic recovery. Verification checkpoints are temporary. Starting a new task
or closing a session releases the old history unless crash review is pending.
These commands require an idle session. Preview remains available during review.
When checkpoints are disabled, the commands report that instead of creating one.
Manual rewind requests and successful restores use existing `RunSuspended` events
with checkpoint ID and restored version in the reason; no new state is introduced.

Promotion conflicts suspend the Run. Resume, abandonment, and force-apply requests
are persisted as Run events. Failed or suspended candidates are retained on session
shutdown. Active processes and unconfirmed tool termination block workspace reset
and delivery.

### Interrupted interactive Runs

With Full and session history enabled, an interactive CLI turn records restart
intent before calling the model. An atomic manifest under
`<runtime_root>/restart/<session-id>.json` identifies the task, Run, source
baseline, original Worktree owner, Snapshot and budget consumption. The original
Worktree owner may differ from the current Run after directory reuse. Checkpoint
labels and CAS references are rebuilt from retained checkpoint manifests.
Normal returns, handled failures and cancellation clear the restart intent.

On `fast-agent go`, only a single interrupted session in the selected workspace
and home can be picked automatically. A process lock excludes live owners.
Explicit `--resume <id>` selects a session; `transactional.auto_resume: false`
disables implicit selection. Without a pending task, resume only restores history.
One-shot commands and other transactional profiles do not auto-continue.

Startup reopens the existing event streams and validates the original Snapshot
and detached checkout without resetting files. Before activation, a Run can
continue only if the original source fingerprint still matches. A safe restart
records `RunResumed` and sends the original task with up to eight recent tool
records. Each includes the tool name, call ID, transaction state and known
outcome. Local records can include a target path and a short edit description.
The summary omits raw replacement text, Shell commands and external arguments.
Recovery uses the remaining budget based on the last persisted usage sample.
Time offline and usage never reported by a provider cannot be measured.
The new turn replans and performs the normal verification and promotion checks.

If the last assistant message still has unanswered tool calls, crash recovery
adds a clearly labelled metadata result for each call before continuing or
asking for review. It matches the call ID, name and arguments against events
from that turn. A recorded result retains its error flag even if the transaction
had not yet committed. Missing or ambiguous evidence leaves the outcome unknown.
These entries do not recreate the original output or imply that a user cancelled
the call. Existing tool results and ordinary cancellation handling are unchanged.

For local Linux Shell calls, the executor records the managed session ID, machine
identity hash, boot ID and PID namespace after launch. An OS reboot on the same
machine or a confirmed empty managed session establishes termination. Missing
evidence, a different machine or an unverifiable session requires operator review.
Programs that detach into another session and remote effects require separate checks.

- Only literal foreground reads from a narrow subset of the existing READ policy
  qualify for a single retry. Each retry has a new tool call ID, passes through
  the coordinator and consumes recovery and tool budgets. Its output enters
  history as a tool result. Another interrupted retry stops for review.
- A write is eligible only if execution recorded the same single regular file
  recognized again on restart. Supported forms include literal echo/printf
  redirection and simple sed substitutions. The original pre-call checkpoint,
  unchanged Git index, and all other managed files are checked. A backup
  checkpoint preserves the pre-restore candidate under ordinary retention rules.
  Recovery restores only the target, validates the version and requests replanning.
  These rules assume trusted local shell startup and executable resolution.
- Ambiguous Shell calls, external effects, verification, rollback and delivery
  interruptions enter `SUSPENDED`. Show the retained path and review controls, and
  do not invoke the model. Missing or inconsistent startup resources still block
  attachment. An interrupted delivery never authorizes a forced overwrite.

During review, `/tx-checkpoints` and `/tx-diff <id>` remain available without
confirmation. For unresolved effects, the CLI asks for confirmation before
`/tx-resume [instruction]`, `/tx-rewind <id>` or an ordinary new request that
discards the candidate. Declining or having no interactive prompt leaves the task
suspended. Known active processes block the action even with confirmation.
The acknowledgement records the last reviewed tool sequence in a Run suspension
event. Another crash still requires checking subsequent operations. Manual rewind
stays suspended and permits ordinary `/tx-resume` or a new task. No remote effect
is automatically replayed.

fast-agent already has a complete tool loop. `ToolRunner.generate_tool_call_response()`
invokes `before_tool_call` once, passes the complete assistant message to
`McpAgent.run_tools()`, and invokes `after_tool_call` with the aggregated tool-result
message.

This is a batch boundary. One assistant message can contain multiple tool calls, so
the existing hooks cannot independently assign transaction IDs, persist intent,
apply policy, checkpoint the workspace, or record the outcome of each side effect.
Changing those hooks to per-call hooks would also change their existing contract and
affect every agent using the tool loop.

Within `McpAgent`, the current execution path is:

```text
McpAgent.run_tools()
  -> _plan_mcp_tool_calls()
  -> _run_parallel_planned_tool_calls()
     or _run_sequential_planned_tool_calls()
  -> _execute_mcp_planned_tool_call()
  -> call_tool()
  -> _call_local_tool()
     or MCPAggregator.call_tool()
```

`_execute_mcp_planned_tool_call()` receives one planned call with its correlation ID,
resolved execution name, arguments, and routing metadata. It is therefore the
narrowest existing boundary that can govern one call without replacing planning,
result aggregation, display, timing, permission handling, or the surrounding agent
loop.

## Decision

### Scope

The first phase adds an opt-in transactional execution path for a single agent,
repository, and run. It supports only local coding capabilities exposed through
`McpAgent`:

- `read_text_file`;
- `write_text_file`;
- `apply_patch`;
- the local shell/bash tool.

Remote MCP tools, child-agent tools, human-input tools, and other built-in tools are
not transactionally governed in this phase.

### Per-call boundary

The optional execution interceptor will wrap the call to `McpAgent.call_tool()` made
by `_execute_mcp_planned_tool_call()`. Eligibility will be determined from explicit
planned-call and local-runtime information before invoking the interceptor; it will
not infer tool kinds from arbitrary remote tool names.

The interceptor contract will:

- receive a typed request containing the run ID, tool-call correlation ID, tool name,
  and JSON arguments;
- receive a typed `call_next` operation for the existing execution path;
- invoke `call_next` at most once;
- return either the real result, a replacement result, or a synthetic denied/error
  result.

When no interceptor is configured, `_execute_mcp_planned_tool_call()` will call the
existing path directly. Disabled mode must preserve current routing, results,
display, timing, and error behavior.

### Execution order

Transactional mode forces the planned calls in a model response through the existing
sequential runner. Only supported local coding tools enter the transactional
interceptor, but all calls in that response remain sequential so an unsupported call
cannot race a governed workspace mutation.

Baseline mode retains the current policy: more than one tool call may execute in
parallel unless fast-agent is globally configured to force sequential execution.

### Transaction semantics

The coordinator built on this boundary will order a supported call as:

```text
persist intent
  -> validate and authorize
  -> create a workspace checkpoint
  -> execute once
  -> record ToolResultReceived (call ID and error flag, no result body)
  -> record committed or failed
  -> return a tool result to the model
```

The event store is the source of transaction facts. Tool result bodies are saved
only by the existing session history, under `tool_results[tool_call_id]` for the
relevant session and agent. That history may contain reduced output or a recovery
handoff; it is not an archive of the result before those transformations. A
received event does not promise that history has already been persisted. Disabled
persistence, interruption before saving, compaction, and session cleanup may make
a historical result unavailable. Artifact storage remains for verification output
and promotion patches. Calls emit `ToolResultReceived`; legacy result-storage
events are no longer supported. Output-byte budgets still count received tool
results even though those bytes are no longer written to a separate artifact.

The project uses "transactional" to mean ordered, observable, and recoverable local
workspace operations. It does not claim database ACID guarantees for arbitrary tool
side effects.

## Guarantees

When transactional mode is enabled for a supported local tool:

- each call retains its model-provided correlation ID and receives a transaction ID;
- intent is durably recorded before the tool side effect begins;
- result receipt is recorded before the transaction is committed;
- workspace writes execute serially;
- policy denial and execution failure produce an explicit tool result;
- recovery and final success are decided by runtime state and deterministic
  verification rather than by the model's completion claim.

When transactional mode is disabled, the existing fast-agent behavior remains the
compatibility baseline.

## Non-goals

The first phase does not:

- rewrite `ToolRunner`, the agent loop, Provider integration, SessionManager,
  compaction, usage tracking, permission handling, or execution environments;
- provide transactional governance for arbitrary remote MCP tools;
- resolve arbitrary external outcomes after a crash;
- guarantee exactly-once execution for external effects;
- implement Saga compensation, parallel writes, path-level locking, or multi-agent
  transactions;
- guarantee rollback of files outside the run worktree, ignored files, nested
  repositories, submodules, dependency environments, or external systems;
- introduce a general policy language or a new long-term memory system.

## Rejected Alternatives

### Change the existing tool hooks to run once per call

Rejected because the hooks currently operate on request and result messages for a
whole batch. Changing that contract would affect all tool-loop users and still mix
transaction concerns into `ToolRunner`.

### Intercept every `McpAgent.call_tool()` invocation

Rejected for the first phase because `call_tool()` is also the routing boundary for
remote MCP and other non-coding tools. The planned-call boundary retains correlation
and execution metadata while allowing explicit local-tool eligibility.

### Add the contract to both `ToolAgent` and `McpAgent` immediately

Rejected because the two classes have separate planning and execution paths. A
shared general contract can be extracted later after the local `McpAgent` path has
proved the invariants.

### Preserve parallel execution for reads and independent writes

Rejected because the current parallel decision is based on call count, not
side-effect class or path conflicts. Safe read parallelism can be added only after
the runtime has explicit effect classification and conflict analysis.

## Consequences

- Transactional mode has additional persistence and checkpoint latency.
- The first implementation is deliberately specific to local coding tools.
- The per-call interceptor must remain optional and typed so it can later become a
  reusable execution contract.
- Domain events and transition rules, persistence stores, the interceptor, and the
  coordinator will be delivered separately so each invariant can be tested before
  the vertical path is enabled.
