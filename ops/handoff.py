"""One finite batch may wait on the existing GPU lock of its named predecessor.

No timers or background restart service. A predecessor which dies releases the
lock but its receipts will not pass the second check.
"""

from ops.batch import digest, dump, now, read


def describe(root, name, marker, guard):
    series = root / "series" / name
    if name == marker["name"]:
        raise ValueError("A series cannot follow itself")
    guard(name, marker["steps"])
    plan = read(series / "plan.json")
    guard(name, plan["steps"])
    if plan["name"] != name or plan["protocol"] != marker["protocol"]:
        raise ValueError("Predecessor plan or protocol mismatch")
    if plan.get("diagnostic"):
        raise ValueError("A separate final diagnostic must be the end of a queue")
    status = read(series / "status.json")
    if status.get("state") == "running":
        if status.get("job") not in {f"{name}-{step}" for step in plan["steps"]}:
            raise ValueError("Predecessor job is outside its plan")
    elif status.get("state") != "complete":
        raise ValueError("Predecessor is not active or complete")
    return dict(name=name, plan=digest(series / "plan.json"))


def completed(root, parent):
    name = parent["name"]
    folder = root / "series" / name
    plan = read(folder / "plan.json")
    status = read(folder / "status.json")
    if (
        digest(folder / "plan.json") != parent["plan"]
        or status.get("state") != "complete"
        or status.get("steps") != plan["steps"]
    ):
        raise ValueError("Lock released without the expected completed predecessor")
    for step in plan["steps"]:
        job = f"{name}-{step}"
        receipt = read(folder / (step + ".json"))
        if receipt["job"] != job or receipt["sha256"] != digest(
            root / "export" / ("kv-" + job + ".tar.gz")
        ):
            raise ValueError("Different predecessor archive")


def acquire(root, lock, marker, after, guard):
    import fcntl

    folder = root / "series" / marker["name"]
    path = folder / "pending.json"
    if not after:
        if path.exists():
            raise ValueError("Existing dependency, supply its original KVLAB_AFTER")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    marker["after"] = describe(root, after, marker, guard)
    if path.exists() and read(path) != marker:
        raise ValueError("Use the original queued source and predecessor")
    if not path.exists():
        if (folder / "plan.json").exists():
            raise ValueError("Cannot change the predecessor on an existing series")
        dump(path, marker)
    started = (folder / "plan.json").exists()
    if not started:
        dump(folder / "status.json", dict(state="waiting", after=after, at=now()))
    print(now(), "waiting for", after, flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        completed(root, marker["after"])
    except BaseException as exc:
        if not started:
            dump(
                folder / "status.json",
                dict(state="blocked", after=after, at=now(), error=repr(exc)),
            )
        raise
    print(now(), "predecessor verified", after, flush=True)
