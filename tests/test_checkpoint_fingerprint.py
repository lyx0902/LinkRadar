"""Portability and strict compatibility of the three quotient checkpoint formats."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")

from parallel_bc import quotient_checkpoint, quotient_checkpoint_dag, quotient_snapshot
from parallel_bc.checkpoint_fingerprint import code_match_kind, identity_matches
from parallel_bc.csr import csr_from_edges
from parallel_bc.tree_quotient import factor_trees, save_quotient
from scripts.audit_checkpoint import audit as audit_chunks
from scripts.audit_snapshot import audit as audit_snapshot


# Digests from the original runs, in kernel order.
HISTORY = [
    (quotient_checkpoint, "e62ff9f9932d516f087879a1f3a415413839379d5ef3f2f4ff0fd191bddbc545"),
    (quotient_checkpoint_dag, "dfcdbd8e36a8b615299cbc74e15f5d950c65ca63be10daa60daab4a63feab8ff"),
    (quotient_snapshot, "011c87cce5a43c915e2d6cf7439df3271aac23493c53d64f74d39947e2a5bad5"),
]


@pytest.mark.parametrize("module,old", HISTORY)
def test_checkout_line_endings_and_real_changes(tmp_path, monkeypatch, module, old):
    original = Path(module.__file__)
    expected = module.checkpoint_code_digest()
    monkeypatch.setattr(module, "__file__", str(tmp_path / original.name))
    for ending in (b"\n", b"\r\n"):
        for src in original.parent.glob("*.py"):
            data = src.read_bytes().replace(b"\r\n", b"\n")
            (tmp_path / src.name).write_bytes(data.replace(b"\n", ending))
        assert module.checkpoint_code_digest() == expected
    assert code_match_kind(expected, expected) == "exact"
    assert code_match_kind(old, expected) == "compatible_v1"
    for other, digest in HISTORY:
        if other is not module:
            assert code_match_kind(digest, expected) == "mismatch"

    # An old digest must never be accepted solely because it is known.
    with (tmp_path / "brandes.py").open("ab") as f:
        f.write(b"\nchanged = True\n")
    changed = module.checkpoint_code_digest()
    assert code_match_kind(expected, changed) == "mismatch"
    assert code_match_kind(old, changed) == "mismatch"


@pytest.mark.parametrize("module,old", HISTORY)
def test_historical_resume_preserves_identity(tmp_path, module, old):
    q = factor_trees(csr_from_edges([(0, 1), (1, 2), (2, 3), (3, 0), (0, 4)]))
    cache = save_quotient(q, tmp_path / "cache")
    run = tmp_path / "run"
    opts = dict(threads=1, batch_size=1, chunk_size=2, seed=7)
    module.checkpoint_contributions(q, run, max_chunks=1, **opts)
    path = run / "manifest.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    current = stored["identity"].copy()
    stored["identity"]["code_sha256"] = old
    path.write_text(json.dumps(stored), encoding="utf-8")
    before = path.read_bytes()
    if module is quotient_snapshot:
        result = audit_snapshot(run, cache)
        assert result["code_matches_current"]
    else:
        result = audit_chunks(run)
    assert result["code_match_kind"] == "compatible_v1"
    for key in ("graph_sha256", "cpu_affinity", "environment", "extra"):
        assert not identity_matches(dict(stored["identity"], **{key: "changed"}), current)
    with pytest.raises(ValueError, match="identity mismatch"):
        module.checkpoint_contributions(q, run, resume=True, **dict(opts, seed=8))
    assert path.read_bytes() == before

    row = module.checkpoint_contributions(q, run, resume=True, **opts)
    assert row["new_chunks"] == 1 and row["exact_all_sources"]
    assert row["code_sha256"] == old
    assert json.loads(path.read_text(encoding="utf-8"))["identity"] == stored["identity"]
    np.testing.assert_allclose(np.load(run / "bc_raw.npy"), [3.5, 1, 0.5, 1, 0])
