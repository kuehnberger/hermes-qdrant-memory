"""Tests for the qdrant memory provider's compression-checkpoint hook.

``on_pre_compress`` is the lifecycle hook Hermes fires as the bridge to the
next session, right before it compresses the current transcript. These tests
are fully in-process: a fake backend client, no Qdrant, no embedder, no model
download. They assert the checkpoint is written with an idempotent,
session-derived id, fails closed on backend errors, never raises, and — most
importantly — that checkpoints are excluded from recall by construction.
"""

from plugins.memory.qdrant import (
    SPARSE_VECTOR_NAME,
    QdrantMemoryProvider,
    _REQUIRED_PAYLOAD_INDEXES,
    _checkpoint_clause,
    _recall_filter,
)


class _FakeClient:
    """Records upsert calls; optionally fails to prove fail-closed behaviour."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict] = []

    def upsert(self, collection_name=None, points=None, wait=True, **kw):
        self.calls.append(
            {"collection_name": collection_name, "points": points, "wait": wait}
        )
        if self.fail:
            raise RuntimeError("simulated upsert failure")


def _armed(provider) -> "QdrantMemoryProvider":
    provider._client = _FakeClient()
    provider._initialized = True
    provider._hybrid_active = False
    provider._last_session_id = "sess-xyz"
    return provider


def test_on_pre_compress_writes_idempotent_checkpoint(qdrant_provider):
    p = _armed(qdrant_provider)
    msgs = [{"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"}]

    out = p.on_pre_compress(msgs)
    assert out == ""  # contributes no text to the compressor

    assert len(p._client.calls) == 1
    call = p._client.calls[0]
    assert call["collection_name"] == p._collection
    (pt,) = call["points"]
    assert pt["id"] == "ckpt::sess-xyz"            # session-derived -> idempotent
    assert set(pt["vector"]) == {"dense"}          # dense only, zero vector
    assert pt["vector"]["dense"] == [0.0] * p._vector_size
    pl = pt["payload"]
    assert pl["kind"] == "checkpoint"
    assert pl["checkpoint"] is True
    assert pl["session_id"] == "sess-xyz"
    assert pl["turn_count"] == 2
    assert pl["source"] == "on_pre_compress"
    assert "timestamp" in pl and "timestamp_iso" in pl


def test_checkpoint_overwrites_same_session(qdrant_provider):
    p = _armed(qdrant_provider)
    p.on_pre_compress([{"role": "user", "content": "a"}])
    p.on_pre_compress([{"role": "user", "content": "b"}])
    ids = [c["points"][0]["id"] for c in p._client.calls]
    assert ids == ["ckpt::sess-xyz", "ckpt::sess-xyz"]   # same id -> Qdrant overwrite


def test_no_session_skips_write(qdrant_provider):
    p = qdrant_provider
    p._client = _FakeClient()
    p._initialized = True
    p._hybrid_active = False
    p._last_session_id = ""

    out = p.on_pre_compress([{"role": "user", "content": "x"}])
    assert out == ""
    assert p._client.calls == []


def test_on_pre_compress_never_raises(qdrant_provider):
    p = _armed(qdrant_provider)
    p._client = _FakeClient(fail=True)

    # A failed checkpoint must not surface to the caller or break compression.
    out = p.on_pre_compress([{"role": "user", "content": "x"}])
    assert out == ""


def test_hybrid_checkpoint_includes_zero_sparse(qdrant_provider):
    p = _armed(qdrant_provider)
    p._hybrid_active = True
    p.on_pre_compress([{"role": "user", "content": "x"}])
    pt = p._client.calls[0]["points"][0]
    assert SPARSE_VECTOR_NAME in pt["vector"]
    assert pt["vector"][SPARSE_VECTOR_NAME] == {"indices": [], "values": []}


def test_recall_filter_excludes_checkpoint_kind():
    f = _recall_filter({"session_id": "s1"})
    assert _checkpoint_clause() in f["must_not"]


def test_recall_filter_excludes_checkpoint_without_scope():
    f = _recall_filter()
    assert _checkpoint_clause() in f["must_not"]
    assert {"key": "archived", "match": {"value": True}} in f["must_not"]


def test_checkpoint_clause_shape():
    assert _checkpoint_clause() == {"key": "kind", "match": {"value": "checkpoint"}}


# -- payload indexes: the sweep must run on an EXISTING collection ------------
#
# Regression: the payload indexes were created only inside the
# "collection does not exist" branch of initialize(), so a store built by an
# earlier release never gained a later index. The live 495k-point
# `hermes_memories` carried only `source` + `session_id` while every recall also
# filters on `archived` and `kind` — an unindexed clause is a full payload scan
# per recall and fails silently. These two tests pin both halves: the sweep runs
# on a pre-existing collection, and the index list cannot drift from the filter
# builders.


class _InitClient:
    """Fake QdrantClient: the collection ALREADY EXISTS; records index calls.

    Drives the real ``initialize()`` path, not ``_ensure_payload_indexes()``
    directly — a test that calls the method can never notice that
    initialize() stopped calling it, which is exactly the bug being pinned
    (the sweep used to live inside the "collection does not exist" branch).
    """

    def __init__(self, existing: set[str]) -> None:
        self.existing = existing
        self.index_calls: list[tuple[str, str]] = []
        self.collections_created: list[str] = []

    def get_collections(self):
        names = sorted(self.existing)

        class _N:
            def __init__(self, name: str) -> None:
                self.name = name

        class _C:
            def __init__(self) -> None:
                self.collections = [_N(n) for n in names]

        return _C()

    def create_collection(self, collection_name=None, **kw):
        self.collections_created.append(collection_name)
        self.existing.add(collection_name)

    def create_payload_index(self, collection_name=None, field_name=None,
                            field_schema=None, **kw):
        self.index_calls.append((field_name, str(field_schema)))

    def get_collection(self, name):
        raise RuntimeError("dense-only path is not under test")

    def close(self):
        pass


def _initialize_with(qdrant_provider, client, monkeypatch):
    """Run initialize() against *client*, bypassing the real client ctor.

    initialize() does ``from qdrant_client import QdrantClient`` INSIDE the
    function, so the injection point is the attribute on the qdrant_client
    module. monkeypatch restores it automatically — a hand-rolled save/restore
    here leaked a stub into every later test and silently slowed the suite.
    """
    import qdrant_client

    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda *a, **kw: client)
    qdrant_provider._url = "http://127.0.0.1:6333"
    qdrant_provider._api_key = ""
    qdrant_provider._hybrid_requested = False
    qdrant_provider.initialize(session_id="s1")
    return client


def test_payload_indexes_created_on_existing_collection(qdrant_provider, monkeypatch):
    """initialize() on an ALREADY-EXISTING collection still creates the indexes.

    This is the regression: the sweep was inside the create-only branch, so a
    pre-existing store never gained ``archived`` or ``kind`` — an unindexed
    clause is a full payload scan on every recall and nothing errors.
    """
    client = _InitClient({"hermes_memories"})
    _initialize_with(qdrant_provider, client, monkeypatch)
    assert client.collections_created == [], (
        "collection already existed but was re-created"
    )
    got = {f for f, _ in client.index_calls}
    want = {f for f, _ in _REQUIRED_PAYLOAD_INDEXES}
    assert got == want, f"missing index sweep on existing collection: {want - got}"


def test_payload_indexes_created_on_fresh_collection(qdrant_provider, monkeypatch):
    """Positive control: a brand-new collection also gets every index."""
    client = _InitClient(set())
    _initialize_with(qdrant_provider, client, monkeypatch)
    assert client.collections_created == ["hermes_memories"]
    got = {f for f, _ in client.index_calls}
    want = {f for f, _ in _REQUIRED_PAYLOAD_INDEXES}
    assert got == want, f"missing index sweep on fresh collection: {want - got}"


def test_payload_index_list_covers_every_recall_filter_field():
    """Drift guard: every field the filter builders emit must be indexed.

    The index list is the single source of truth for what the sweep creates, so
    a new filter clause added without its index is caught here rather than
    discovered as an unexplained latency regression months later.
    """
    f = _recall_filter({"session_id": "s1"})
    fields = set()
    for clause in f["must"] + f["must_not"]:
        fields.add(clause["key"])
    # The checkpoint and archived clauses are both must_not entries above.
    assert {"session_id", "archived", "kind"} <= fields

    indexed = {field for field, _ in _REQUIRED_PAYLOAD_INDEXES}
    missing = fields - indexed
    assert not missing, (
        f"recall filters on {sorted(missing)} but _REQUIRED_PAYLOAD_INDEXES "
        f"does not create an index for it — an unindexed clause is a full "
        f"payload scan per recall"
    )
