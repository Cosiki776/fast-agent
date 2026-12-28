from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from fast_agent.tools.shell_process_evidence import discard_shell_process, shell_process_scope
from fast_agent.transactional.checkpoint.promotion import PromotionRejectedError
from fast_agent.transactional.run_events import (
    PromotionApplied,
    PromotionRejected,
    RunAbandoned,
    RunAgentCompleted,
    RunFailed,
    RunForceApplyRequested,
    RunResumed,
    RunState,
    RunSuspended,
    RunVerificationBlocked,
    RunVerificationFailed,
    RunVerificationStarted,
    RunVerified,
)
from fast_agent.transactional.verification import (
    CompletionVerificationError,
    VerificationAdmissionError,
    VerificationSpec,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from fast_agent.transactional.budget import RunBudgetTracker
    from fast_agent.transactional.checkpoint.promotion import PromotionResult
    from fast_agent.transactional.models import RunId
    from fast_agent.transactional.storage.run_event_store import SQLiteRunEventStore
    from fast_agent.transactional.verification import CompletionVerifier

ResultT = TypeVar("ResultT")


class TransactionalRunTerminatedError(RuntimeError):
    """Raised when a caller tries to continue a failed transactional run."""


class VerificationWorkspaceChangedError(RuntimeError):
    """Raised when a successful verification command mutates the candidate workspace."""


class TransactionalCodingRun:
    """Guard one transactional run's agent turns with shared state and budget."""

    def __init__(
        self,
        run_id: RunId,
        run_events: SQLiteRunEventStore,
        budget: RunBudgetTracker,
        *,
        verifier: CompletionVerifier | None = None,
        verification_spec: VerificationSpec | None = None,
        workspace: Path | None = None,
        workspace_version: Callable[[], str] | None = None,
        initial_workspace_version: str | None = None,
        promote: Callable[[str], PromotionResult] | None = None,
        create_verification_checkpoint: Callable[[], str] | None = None,
        restore_verification_checkpoint: Callable[[str], str] | None = None,
        release_verification_checkpoint: Callable[[str], None] | None = None,
        has_candidate: Callable[[], bool] | None = None,
    ) -> None:
        checkpoint_callbacks = (
            create_verification_checkpoint,
            restore_verification_checkpoint,
            release_verification_checkpoint,
        )
        if any(callback is None for callback in checkpoint_callbacks) and any(
            callback is not None for callback in checkpoint_callbacks
        ):
            raise ValueError("Verification checkpoint callbacks must be configured together")
        self.run_id = run_id
        self._run_events = run_events
        self._budget = budget
        self._verifier = verifier
        self._verification_spec = verification_spec
        self._workspace = workspace
        self._workspace_version = workspace_version
        self._initial_workspace_version = initial_workspace_version
        self._promote = promote
        self._create_verification_checkpoint = create_verification_checkpoint
        self._restore_verification_checkpoint = restore_verification_checkpoint
        self._release_verification_checkpoint = release_verification_checkpoint
        self._has_candidate = has_candidate
        self.restart_directory: Path | None = None

    def bind_candidate(
        self,
        workspace: Path,
        initial_version: str,
        verifier: CompletionVerifier | None,
    ) -> None:
        """Activate verification only after the deferred candidate has been materialized."""
        self._workspace = workspace
        self._initial_workspace_version = initial_version
        self._verifier = verifier

    @property
    def state(self) -> RunState:
        return self._run_events.replay(self.run_id).state

    def resume(self, *, automatic: bool = False) -> None:
        reason = "automatic crash recovery" if automatic else "/tx-resume"
        self._run_events.append(RunResumed(run_id=self.run_id, reason=reason))
        if not automatic:
            self._budget.reset()

    def rewind(self, checkpoint_id: str, restore: Callable[[str], str]) -> str:
        """Invalidate completion before changing files; remain suspended even on failure."""
        self.require_stopped_tools()
        self._run_events.append(
            RunSuspended(run_id=self.run_id, reason=f"Manual rewind requested: {checkpoint_id}")
        )
        version = restore(checkpoint_id)
        self._run_events.append(
            RunSuspended(
                run_id=self.run_id, reason=f"Manual rewind completed: {checkpoint_id}; {version}"
            )
        )
        return version

    def require_stopped_tools(self) -> None:
        """Unconfirmed process termination requires external reconciliation."""
        for stored in reversed(self._run_events.events_for_run(self.run_id)):
            if isinstance(stored.event, RunSuspended) and stored.event.reviewed_through is not None:
                return
            if isinstance(stored.event, RunFailed) and any(
                marker in stored.event.reason
                for marker in ("uncertain", "termination could not be confirmed")
            ):
                raise TransactionalRunTerminatedError(
                    "Tool termination was not confirmed; resolve the running process before "
                    "resetting or applying this workspace."
                )

    def abandon(self) -> None:
        if self.state not in {
            RunState.PROMOTED,
            RunState.AGENT_COMPLETED,
            RunState.VERIFIED,
            RunState.ABANDONED,
        }:
            self._run_events.append(RunAbandoned(run_id=self.run_id, reason="new user task"))

    def force_apply(self, promote: Callable[[str], PromotionResult]) -> None:
        if self._workspace_version is None or self._workspace is None:
            raise ValueError("No candidate workspace to apply")
        self._run_events.append(
            RunForceApplyRequested(run_id=self.run_id, reason="/tx-force-apply")
        )
        try:
            result = promote(self._workspace_version())
        except Exception as exc:
            self._run_events.append(RunSuspended(run_id=self.run_id, reason=str(exc)))
            raise
        self._run_events.append(
            PromotionApplied(
                run_id=self.run_id,
                workspace_version=result.workspace_version,
                patch_artifact_id=result.patch_artifact_id,
            )
        )

    async def call_agent_once(self, call: Callable[[], Awaitable[ResultT]]) -> ResultT:
        self._require_not_blocked()
        if self.state in {
            RunState.FAILED,
            RunState.VERIFIED,
            RunState.AGENT_COMPLETED,
            RunState.PROMOTED,
            RunState.PROMOTION_REJECTED,
        }:
            raise TransactionalRunTerminatedError(
                f"Transactional run '{self.run_id}' is terminal ({self.state.value})"
            )
        try:
            return await self._call_until_verified(call, None)
        except (CompletionVerificationError, PromotionRejectedError, VerificationAdmissionError):
            raise
        except Exception as exc:
            self.fail(f"agent turn failed: {type(exc).__name__}: {exc}")
            raise

    async def call_agent_until_verified(
        self,
        call: Callable[[], Awaitable[ResultT]],
        retry: Callable[[str], Awaitable[ResultT]],
    ) -> ResultT:
        self._require_not_blocked()
        if self.state in {
            RunState.FAILED,
            RunState.VERIFIED,
            RunState.AGENT_COMPLETED,
            RunState.PROMOTED,
            RunState.PROMOTION_REJECTED,
        }:
            raise TransactionalRunTerminatedError(
                f"Transactional run '{self.run_id}' is terminal ({self.state.value})"
            )
        try:
            return await self._call_until_verified(call, retry)
        except (PromotionRejectedError, VerificationAdmissionError):
            raise
        except Exception as exc:
            self.fail(f"agent turn failed: {type(exc).__name__}: {exc}")
            raise

    def _require_not_blocked(self) -> None:
        if self.state in {RunState.SUSPENDED, RunState.ABANDONED}:
            raise TransactionalRunTerminatedError("Use /tx-resume to continue retained edits")
        if self.state is RunState.VERIFICATION_BLOCKED:
            raise VerificationAdmissionError(
                "Verification is blocked; candidate edits are retained. "
                "Use /tx-verify <command> to retry verification on this Worktree."
            )

    async def retry_verification(self, command: str, retry: Callable[[str], Awaitable[str]]) -> str:
        """Explicit same-session retry; never call the model before verifying the candidate."""
        if self.state is not RunState.VERIFICATION_BLOCKED:
            raise ValueError("Verification retry requires a verification-blocked Run")
        if not command.strip():
            raise ValueError("A non-empty verification command is required")
        previous = self._verification_spec
        if previous is None:
            raise ValueError("Verification retry requires an existing verification configuration")
        self._verification_spec = VerificationSpec(
            command=command,
            timeout_seconds=previous.timeout_seconds,
            max_evidence_bytes=previous.max_evidence_bytes,
        )
        self._budget.resume_after_user_input()
        try:
            if not self._budget.check_wall_time().allowed:
                raise TransactionalRunTerminatedError(
                    "Transactional run wall-time budget is exhausted"
                )
            try:
                await self._verify_completion()
            except CompletionVerificationError as exc:
                evidence = exc.result.evidence

                async def repair() -> str:
                    return await retry(evidence)

                return await self._call_until_verified(repair, retry)
            return "Verification passed; delivery checks completed for the retained candidate."
        except (VerificationAdmissionError, PromotionRejectedError):
            raise
        except Exception as exc:
            self.fail(f"verification retry failed: {type(exc).__name__}: {exc}")
            raise

    async def _call_until_verified(
        self,
        call: Callable[[], Awaitable[ResultT]],
        retry: Callable[[str], Awaitable[ResultT]] | None,
    ) -> ResultT:
        next_call = call
        while True:
            wall_time = self._budget.check_wall_time()
            if not wall_time.allowed:
                self.fail("budget exhausted: wall_time")
                raise TransactionalRunTerminatedError(
                    "Transactional run wall-time budget is exhausted"
                )
            result = await next_call()
            try:
                await self._verify_completion()
            except CompletionVerificationError as exc:
                if retry is None:
                    raise
                evidence = exc.result.evidence

                async def retry_call() -> ResultT:
                    return await retry(evidence)

                next_call = retry_call
                continue
            return result

    async def _verify_completion(self) -> None:
        if self._has_candidate is not None and not self._has_candidate():
            self._run_events.append(
                RunAgentCompleted(
                    run_id=self.run_id,
                    workspace_version=self._initial_workspace_version or "",
                )
            )
            return
        if (
            self.state is not RunState.VERIFICATION_BLOCKED
            and self._initial_workspace_version is not None
            and self._workspace_version is not None
            and self._workspace_version() == self._initial_workspace_version
        ):
            self._run_events.append(
                RunAgentCompleted(
                    run_id=self.run_id, workspace_version=self._initial_workspace_version
                )
            )
            return
        if self._verification_spec is None:
            if self._promote is not None:
                if self._workspace_version is None:
                    raise RuntimeError("Workspace promotion requires a version provider")
                candidate_version = self._workspace_version()
                self._run_events.append(
                    RunAgentCompleted(run_id=self.run_id, workspace_version=candidate_version)
                )
                self._promote_completion(candidate_version)
            return
        if self._verifier is None:
            raise RuntimeError("Configured verification requires a verifier")
        if self._workspace is None or self._workspace_version is None:
            raise RuntimeError("Completion verifier requires a workspace and version provider")
        candidate_version = self._workspace_version()
        verification_checkpoint = (
            self._create_verification_checkpoint()
            if self._create_verification_checkpoint is not None
            else None
        )
        try:
            await self._complete_verification(candidate_version, verification_checkpoint)
        finally:
            if (
                verification_checkpoint is not None
                and self._release_verification_checkpoint is not None
            ):
                self._release_verification_checkpoint(verification_checkpoint)

    async def _complete_verification(
        self,
        candidate_version: str,
        verification_checkpoint: str | None,
    ) -> None:
        assert self._verification_spec is not None
        assert self._verifier is not None
        assert self._workspace is not None
        assert self._workspace_version is not None
        started = self._run_events.append(
            RunVerificationStarted(
                run_id=self.run_id,
                command=self._verification_spec.command,
            )
        )
        try:
            with shell_process_scope(self.restart_directory, f"{started.sequence:032x}"):
                result = await self._verifier.verify(self._verification_spec, self._workspace)
        except VerificationAdmissionError as exc:
            self._run_events.append(RunVerificationBlocked(run_id=self.run_id, reason=str(exc)))
            self._budget.pause_for_user_input()
            raise VerificationAdmissionError(
                f"{exc}\nCandidate retained at: {self._workspace}\n"
                "Run is waiting for verification configuration. "
                "Use /tx-verify <command> in this session; the replacement command "
                "will be checked by Policy again."
            ) from exc
        discard_shell_process(self.restart_directory, f"{started.sequence:032x}")
        verified_version = self._workspace_version()
        workspace_changed = verified_version != candidate_version
        workspace_restored = False
        if workspace_changed and verification_checkpoint is not None:
            if self._restore_verification_checkpoint is None:
                raise RuntimeError("Verification checkpoint restore is unavailable")
            self._restore_verification_checkpoint(verification_checkpoint)
            restored_version = self._workspace_version()
            if restored_version != candidate_version:
                raise RuntimeError("Could not restore the pre-verification Agent workspace")
            workspace_restored = True
        if not result.passed:
            self._run_events.append(
                RunVerificationFailed(
                    run_id=self.run_id,
                    exit_code=result.exit_code,
                    timed_out=result.timed_out,
                    stdout_artifact_id=result.stdout_artifact_id,
                    stderr_artifact_id=result.stderr_artifact_id,
                )
            )
            raise CompletionVerificationError(result)
        if workspace_changed:
            if not workspace_restored:
                self._run_events.append(
                    RunVerificationFailed(
                        run_id=self.run_id,
                        exit_code=result.exit_code,
                        timed_out=result.timed_out,
                        stdout_artifact_id=result.stdout_artifact_id,
                        stderr_artifact_id=result.stderr_artifact_id,
                    )
                )
                raise VerificationWorkspaceChangedError(
                    "Completion verification modified non-ignored workspace files; "
                    "refused promotion because no verification checkpoint was available"
                )
            verified_version = candidate_version
        self._run_events.append(
            RunVerified(
                run_id=self.run_id,
                workspace_version=verified_version,
                stdout_artifact_id=result.stdout_artifact_id,
                stderr_artifact_id=result.stderr_artifact_id,
            )
        )
        self._promote_completion(verified_version)

    def _promote_completion(self, candidate_version: str) -> None:
        if self._promote is not None:
            try:
                promotion = self._promote(candidate_version)
            except PromotionRejectedError as exc:
                self._run_events.append(
                    PromotionRejected(
                        run_id=self.run_id,
                        reason=exc.reason,
                        patch_artifact_id=exc.patch_artifact_id,
                    )
                )
                self._run_events.append(RunSuspended(run_id=self.run_id, reason=exc.reason))
                raise
            self._run_events.append(
                PromotionApplied(
                    run_id=self.run_id,
                    workspace_version=promotion.workspace_version,
                    patch_artifact_id=promotion.patch_artifact_id,
                )
            )

    def fail(self, reason: str) -> None:
        if self.state is not RunState.FAILED:
            self._run_events.append(RunFailed(run_id=self.run_id, reason=reason))
