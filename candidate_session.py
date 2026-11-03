"""Finalization contract. No pretend OS isolation or candidate-owned attestations."""
from contextlib import contextmanager
from pathlib import Path

from correction_layer import require, sha256


@contextmanager
def exclusive_candidate(root):
    # A cooperative lock does not exclude unrelated Windows/native writers.
    # No verified OS exclusion + read-only Chroma backend exists in this project.
    require(False, "NOT_VERIFIED: OS-exclusive immutable candidate session and Chroma persistence/read-only backend unavailable")
    yield  # pragma: no cover


def content_inventory(root, state):
    from revision_safety import inside
    registered = set(state["inputs"])
    for entry in state["stages"].values():
        registered.update(entry["sha256"])
    inventory = {}
    for path in sorted(Path(root).rglob("*")):
        inside(root, path)
        require(not path.is_symlink() and not path.is_junction(), "candidate symlink/junction forbidden")
        relative = path.relative_to(root).as_posix()
        require(not relative.endswith(".tmp"), f"partial artifact: {relative}")
        if path.is_file():
            require(path.stat().st_nlink == 1, "candidate hardlink forbidden")
            if relative in ("revision.json", "acceptance.json"):
                continue
            require(relative in registered or relative.startswith(("cache/", "chroma_db/")),
                    f"unregistered artifact: {relative}")
            inventory[relative] = sha256(path.read_bytes())
    require(registered <= set(inventory), "missing candidate output/input")
    return inventory


def finalization_evidence(root, state, session, validator):
    """Session owns OS exclusion AND a persisted read-only database view throughout."""
    session.assert_exclusive()
    session.assert_persistence_complete()
    before = content_inventory(root, state)
    with session.readonly_client() as client:
        result = validator(root, client)
    session.assert_persistence_complete()
    session.assert_exclusive()
    require(content_inventory(root, state) == before, "candidate changed during validation/persistence")
    result["content_sha256"] = before
    result["isolation"] = session.evidence()
    require(result["isolation"].get("exclusive") is True and result["isolation"].get("persistence_complete") is True,
            "NOT_VERIFIED: incomplete isolation/persistence evidence")
    return result
