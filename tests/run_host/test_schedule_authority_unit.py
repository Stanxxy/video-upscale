"""Unit tests for PositionRunSchedule authority-check gating (no Cassandra required)."""

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from service.analysis_run_schedule import OwnerPositionRunSchedule, PositionRunSchedule
from service.analysis_run_worker import PROVIDER_BATCH_STAGE, WAITING_PROVIDER


def _make_run(owner_kind="account"):
    run_id = uuid4()
    registered_at = datetime(2026, 11, 16, 3, 0, 0, tzinfo=timezone.utc)
    return SimpleNamespace(
        registered_at=registered_at,
        spec=SimpleNamespace(
            run_id=run_id,
            video_id="vid-1",
            owner=SimpleNamespace(kind=owner_kind, principal_id="acct-1"),
            workflow_id="position_dag_v1",
        ),
    )


def _hint_row(run):
    return SimpleNamespace(
        job_id=str(run.spec.run_id),
        last_heartbeat_at=run.registered_at,
        video_id=run.spec.video_id,
        job_state="PENDING",
        owner_instance_id="",
    )


def _lifecycle_row(run, job_state, *, last_heartbeat_at=None, waiting_until=None):
    stage = PROVIDER_BATCH_STAGE if job_state == WAITING_PROVIDER else ""
    stage_message = (
        json.dumps(
            {
                "wake_at": waiting_until.isoformat(),
                "submitted_at": (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),
            }
        )
        if job_state == WAITING_PROVIDER and waiting_until is not None
        else ""
    )
    return SimpleNamespace(
        job_id=str(run.spec.run_id),
        video_id=run.spec.video_id,
        user_id=run.spec.owner.principal_id,
        pipeline_kind=run.spec.workflow_id,
        job_state=job_state,
        last_heartbeat_at=last_heartbeat_at or datetime.now(timezone.utc),
        stage=stage,
        stage_message=stage_message,
    )


def _build_schedule(run, lifecycle_row, *, owner_kind=None, authority_error=None):
    calls = {"authority": 0, "dispatch": 0, "deletes": 0}

    async def resolve_delivery_run(run_id):
        assert run_id == run.spec.run_id
        return run

    async def authority(candidate):
        calls["authority"] += 1
        if authority_error is not None:
            raise authority_error

    async def dispatch(run_id):
        calls["dispatch"] += 1
        return None

    dispatcher = SimpleNamespace(
        keyspace="video_analysis",
        checkpoint_timeout=5.0,
        lease_seconds=60,
        proposals=SimpleNamespace(resolve_delivery_run=resolve_delivery_run),
        _version=lambda _r: None,
        _authority=authority,
        dispatch=dispatch,
    )
    queue = (
        OwnerPositionRunSchedule(dispatcher, owner_kind=owner_kind)
        if owner_kind
        else PositionRunSchedule(dispatcher)
    )

    state_box = {"row": lifecycle_row}

    async def fake_execute(query, values, *, conditional=False):
        if "FROM video_analysis.job_lifecycle" in query:
            return [] if state_box["row"] is None else [state_box["row"]]
        if query.startswith("DELETE FROM video_analysis.job_recovery_index"):
            calls["deletes"] += 1
            return []
        raise AssertionError(f"unexpected query: {query}")

    queue._execute = fake_execute
    return queue, calls, state_box


@pytest.mark.asyncio
@pytest.mark.parametrize("job_state", ["INTERRUPTED", "FAILED", "CANCELLED", "AWAITING_CORRECTION"])
async def test_non_actionable_terminal_or_interrupted_skips_authority(job_state):
    run = _make_run()
    queue, calls, _ = _build_schedule(
        run,
        _lifecycle_row(run, job_state),
        owner_kind="account",
        authority_error=AssertionError("authority must not be called for non-actionable hints"),
    )
    attempt = await queue._process(run.spec.run_id.int % 16, _hint_row(run))
    assert attempt.status == "explicit_recovery_required"
    assert calls == {"authority": 0, "dispatch": 0, "deletes": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("age_seconds,expected", [(10, "running"), (3600, "explicit_recovery_required")])
async def test_running_active_or_expired_skips_authority(age_seconds, expected):
    run = _make_run()
    hb = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
    queue, calls, _ = _build_schedule(
        run,
        _lifecycle_row(run, "RUNNING", last_heartbeat_at=hb),
        owner_kind="account",
        authority_error=AssertionError("authority must not be called while RUNNING"),
    )
    attempt = await queue._process(run.spec.run_id.int % 16, _hint_row(run))
    assert attempt.status == expected
    assert calls == {"authority": 0, "dispatch": 0, "deletes": 0}


@pytest.mark.asyncio
async def test_parked_waiting_provider_skips_authority_until_due():
    run = _make_run()
    future = datetime.now(timezone.utc) + timedelta(minutes=10)
    queue, calls, _ = _build_schedule(
        run,
        _lifecycle_row(run, WAITING_PROVIDER, waiting_until=future),
        owner_kind="account",
        authority_error=AssertionError("authority must not be called before wake time"),
    )
    attempt = await queue._process(run.spec.run_id.int % 16, _hint_row(run))
    assert attempt.status == "waiting"
    assert calls == {"authority": 0, "dispatch": 0, "deletes": 0}


@pytest.mark.asyncio
async def test_pending_and_due_waiting_provider_still_enforce_authority():
    for lifecycle in (None, "PENDING", WAITING_PROVIDER):
        run = _make_run()
        row = (
            None
            if lifecycle is None
            else _lifecycle_row(
                run,
                lifecycle,
                waiting_until=datetime.now(timezone.utc) - timedelta(seconds=5),
            )
        )
        queue, calls, _ = _build_schedule(
            run,
            row,
            owner_kind="account",
            authority_error=PermissionError("revoked"),
        )
        with pytest.raises(PermissionError, match="revoked"):
            await queue._process(run.spec.run_id.int % 16, _hint_row(run))
        assert calls == {"authority": 1, "dispatch": 0, "deletes": 0}


@pytest.mark.asyncio
async def test_completed_hint_still_enforces_authority_before_retiring():
    run = _make_run()
    queue, calls, _ = _build_schedule(
        run,
        _lifecycle_row(run, "COMPLETED"),
        owner_kind="account",
        authority_error=PermissionError("revoked"),
    )
    with pytest.raises(PermissionError, match="revoked"):
        await queue._process(run.spec.run_id.int % 16, _hint_row(run))
    assert calls == {"authority": 1, "dispatch": 0, "deletes": 0}
