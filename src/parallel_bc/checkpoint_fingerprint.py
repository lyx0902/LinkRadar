"""Source identity for quotient checkpoints. Data hashes always use raw bytes."""
import hashlib
from pathlib import Path


def source_digest(module_file, filenames):
    """Hash the ordered v1 inputs, ignoring only the CR in CRLF line endings."""
    digest = hashlib.sha256()
    for name in filenames:
        digest.update(name.encode())
        digest.update(Path(module_file).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


# The checkpoint modules hash themselves. Bind each reviewed pre-fix build to
# exactly one post-fix source digest, never to a format or an arbitrary version.
# Reproduced from v1.0.0 in this order: original experiments (only brandes.py
# CRLF), GitHub ZIP (all LF), Windows checkout (all CRLF). Do not extend this
# table for changes to the numerical kernels or the checkpoint protocol.
_PREVIOUS_DIGESTS = {
    # Legacy chunks
    "526ad8fc618449fd51e889bfa563ed42dc4f91264be844c0757df4d30aeab126": (
        "e62ff9f9932d516f087879a1f3a415413839379d5ef3f2f4ff0fd191bddbc545",
        "08f55c27dcdf0041ada554e4220e4dd1191145568432a4d8a12e0724edfd3c61",
        "55cbd587a1cc91ef3d0d92e67e971fa495fbdfcd880368cb2ac9b0b2c6378388",
    ),
    # DAG chunks
    "cbe902d0128ed49bc3ec59ab2ecc11edf6545fe8439d53a1be423190c067d51d": (
        "dfcdbd8e36a8b615299cbc74e15f5d950c65ca63be10daa60daab4a63feab8ff",
        "37879725d966e6fcc822081da2e48db9c088a9da9917d456da34ebafcb968670",
        "932e80ad89764a3fb6a2b1e3112390441bd074e53990c097c5d48dbdb1be7579",
    ),
    # DAG cumulative snapshots
    "803d552281463e1b7120ded771ae2aeb9935e10f003d64f72347e8c57151d807": (
        "011c87cce5a43c915e2d6cf7439df3271aac23493c53d64f74d39947e2a5bad5",
        "762ea8574c36d7e521bdbee7cc0eb58a049c17ee967ab8200d3ce4a8a7d2e288",
        "988ce8dc993d88756609a8d7ecb170b83d27f69f30cef03b6f4d7c27ada13e0c",
    ),
}


def code_match_kind(recorded, current):
    if recorded == current:
        return "exact"
    if recorded in _PREVIOUS_DIGESTS.get(current, ()):
        return "compatible_v1"
    return "mismatch"


def identity_matches(recorded, current):
    """Allow a known code alias only. Compare every other field, including extra keys."""
    if not isinstance(recorded, dict):
        return False
    old = recorded.get("code_sha256")
    return (code_match_kind(old, current["code_sha256"]) != "mismatch"
            and recorded == dict(current, code_sha256=old))
