"""src/guardrails/redis_operational_state.py on fakeredis (with Lua, so the
atomic `reserve` script runs as Redis would run it). The behaviour shared with
the other backends is in tests/unit/test_operational_state_backends.py; these
cases check the Redis keys themselves."""

import datetime as dt

import pytest

from data_contracts.schemas import ActionTier
from src.guardrails.redis_operational_state import (
    ACTION_TIMESTAMPS_KEY,
    DRAIN_LEASES_KEY,
    RedisOperationalState,
)

fakeredis = pytest.importorskip("fakeredis")
pytest.importorskip("lupa")


@pytest.fixture
def client():
    return fakeredis.FakeRedis(decode_responses=True)


def test_concurrent_drains_reflects_active_drain_leases(client):
    state = RedisOperationalState(client=client)
    assert state.concurrent_drains() == 0

    state.record_action("a1", ActionTier.DRAIN)
    state.record_action("a2", ActionTier.DRAIN)
    assert state.concurrent_drains() == 2

    state.complete_drain("a1")
    assert state.concurrent_drains() == 1


def test_record_action_only_leases_drains(client):
    state = RedisOperationalState(client=client)
    state.record_action("a1", ActionTier.WARN)
    state.record_action("a2", ActionTier.CORDON)
    assert state.concurrent_drains() == 0
    assert client.zcard(DRAIN_LEASES_KEY) == 0


def test_actions_in_last_hour_prunes_entries_older_than_the_window(client):
    state = RedisOperationalState(client=client)
    now = dt.datetime(2024, 1, 1, 12, 0, 0, tzinfo=dt.UTC)

    state.record_action("old", ActionTier.WARN, now=now - dt.timedelta(hours=2))
    state.record_action("recent", ActionTier.WARN, now=now - dt.timedelta(minutes=30))

    assert state.actions_in_last_hour(now=now) == 1
    # the stale entry is gone from the sorted set, not just excluded from the count
    assert client.zcard(ACTION_TIMESTAMPS_KEY) == 1


def test_actions_in_last_hour_counts_zero_with_no_recorded_actions(client):
    assert RedisOperationalState(client=client).actions_in_last_hour() == 0


def test_record_action_never_drops_two_actions_at_the_same_instant(client):
    state = RedisOperationalState(client=client)
    now = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
    state.record_action("a1", ActionTier.WARN, now=now)
    state.record_action("a2", ActionTier.WARN, now=now)
    assert state.actions_in_last_hour(now=now) == 2


def test_reserve_script_writes_the_lease_expiry(client):
    state = RedisOperationalState(client=client, drain_lease_hours=2)
    now = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
    assert state.reserve("d1", ActionTier.DRAIN, max_concurrent_drains=1, now=now).ok
    assert client.zscore(DRAIN_LEASES_KEY, "d1") == pytest.approx(now.timestamp() + 7200)
    assert client.zscore(ACTION_TIMESTAMPS_KEY, "d1") == pytest.approx(now.timestamp())


def test_missing_redis_url_and_no_client_raises_a_clear_error():
    with pytest.raises(ValueError, match="redis_url"):
        RedisOperationalState()
