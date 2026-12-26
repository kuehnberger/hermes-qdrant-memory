"""Opt-in live end-to-end proof of the payload-index sweep (needs a server).

Run explicitly:

    env -u PYTHONPATH .venv/bin/python -m pytest tests/test_live_index_sweep_e2e.py -q

Skipped by default: it talks to a real Qdrant at QDRANT_URL. It builds a
scratch collection in the OLD release's index shape (session_id + source only),
runs the provider's sweep against it, and asserts every required index appears —
then drops the scratch collection and verifies the production collection's
point count is unchanged. It REFUSES to run if the scratch name equals the
production collection.
"""

import os

import pytest

PROD = "hermes_memories"
SCRATCH = "idx_probe_scratch"


@pytest.mark.skipif(
    not os.environ.get("QDRANT_URL"),
    reason="opt-in: needs QDRANT_URL (never defaults to the live store)",
)
def test_sweep_indexes_an_existing_collection():
    from plugins.memory.qdrant import (
        _REQUIRED_PAYLOAD_INDEXES,
        QdrantMemoryProvider,
    )
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    assert SCRATCH != PROD, "refusing to run against the production collection"
    c = QdrantClient(url=os.environ["QDRANT_URL"])
    # This is a LIVE-STORE check: it asserts the sweep does not disturb a real
    # populated collection. CI's scratch Qdrant has no hermes_memories, so the
    # invariant under test does not exist there — skip rather than fail. (A
    # URL-only guard is not enough: CI sets QDRANT_URL too, and the test then
    # 404'd on the missing collection.)
    try:
        prod_before = c.get_collection(PROD).points_count
    except Exception:
        pytest.skip(f"{PROD} absent on {os.environ['QDRANT_URL']} — not a live store")

    def schema():
        info = c.get_collection(SCRATCH)
        return {k: v.data_type for k, v in (info.payload_schema or {}).items()}

    try:
        c.create_collection(
            SCRATCH,
            vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)},
        )
        # The OLD release's index set: only these two.
        c.create_payload_index(SCRATCH, "session_id", "keyword")
        c.create_payload_index(SCRATCH, "source", "keyword")
        assert set(schema()) == {"session_id", "source"}

        # Drive the REAL initialize() path. Calling _ensure_payload_indexes()
        # directly would pass even if initialize() stopped calling it — which
        # is the exact regression being pinned (verified: this test passed with
        # the bug reintroduced while it called the method directly).
        p = QdrantMemoryProvider()
        p._url = os.environ["QDRANT_URL"]
        p._api_key = ""
        p._collection = SCRATCH
        p._hybrid_requested = False
        import qdrant_client
        _orig = qdrant_client.QdrantClient
        qdrant_client.QdrantClient = lambda *a, **kw: c
        try:
            p.initialize(session_id="e2e")
        finally:
            qdrant_client.QdrantClient = _orig

        want = {f for f, _ in _REQUIRED_PAYLOAD_INDEXES}
        got = set(schema())
        assert not (want - got), f"missing after sweep: {sorted(want - got)}"
    finally:
        c.delete_collection(SCRATCH)

    assert c.get_collection(PROD).points_count == prod_before
