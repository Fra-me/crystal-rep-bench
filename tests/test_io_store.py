import numpy as np
import pytest

from crystalrep.io import read_records, write_records
from crystalrep.store import ArrayStore, TextStore, load_embeddings


def test_records_roundtrip(tmp_path, nacl):
    path = tmp_path / "d.jsonl.gz"
    n = write_records(path, [{"id": "a", "target": 1.5, "structure": nacl}])
    assert n == 1
    (rec,) = read_records(path)
    assert rec["id"] == "a" and rec["target"] == 1.5
    assert rec["structure"] == nacl
    (light,) = read_records(path, with_structure=False)
    assert "structure" not in light


def _vec(i, d=4):
    return {"mean": np.full(d, i, dtype=float), "std": np.full(d, -i, dtype=float)}


def test_array_store_resume_and_finalize(tmp_path):
    root = tmp_path / "emb"
    s = ArrayStore(root, chunk_size=2, meta={"enc": "x"})
    for i in range(3):
        s.add(f"id{i}", _vec(i))
    s.add_failure("bad", "ValueError: boom")
    s.flush()  # simulate a crash after this point

    s2 = ArrayStore(root, chunk_size=2, meta={"enc": "x"})
    assert s2.done_ids() == {"id0", "id1", "id2", "bad"}
    s2.add("id3", _vec(3))
    out = s2.finalize()

    ids, X = load_embeddings(out, "mean")
    assert ids.tolist() == ["id0", "id1", "id2", "id3"]
    assert X.dtype == np.float32 and X.shape == (4, 4)
    np.testing.assert_allclose(X[:, 0], [0, 1, 2, 3])
    _, Xms = load_embeddings(out, "mean_std")
    assert Xms.shape == (4, 8)


def test_store_refuses_changed_config(tmp_path):
    ArrayStore(tmp_path / "e", meta={"enc": "x", "p": 1})
    with pytest.raises(ValueError):
        ArrayStore(tmp_path / "e", meta={"enc": "x", "p": 2})


def test_text_store(tmp_path):
    s = TextStore(tmp_path / "t", chunk_size=1)
    s.add("a", {"text": "hello", "text_masked": "hello"})
    s.add("b", {"text": "world", "text_masked": "world"})
    assert TextStore(tmp_path / "t").done_ids() == {"a", "b"}
    assert s.finalize().exists()
