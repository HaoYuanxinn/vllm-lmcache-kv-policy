"""Start the upstream MP CLI in this process, with two additional registered policies."""

import json
import os
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

from policy.extension import make
from policy.feedback import MODES, Monitored, Observer


def main(register=None):
    if version("lmcache") != "0.5.9":
        raise RuntimeError("Check the upstream controller API before changing LMCache")
    if register is None:
        from policy.mp import register
    from profiling.mp_trace import emit, install

    cfg = json.loads(os.environ.get("KVLAB_POLICY", "{}"))
    path = cfg.pop("table_path", None)
    if path:
        cfg["table"] = json.loads(Path(path).read_text())
    observer = None
    if cfg.get("mode") in MODES.values():
        if not os.getenv("KVLAB_TRACE"):
            raise ValueError("The monitored experiment requires trace evidence")
        observer = Observer(cfg.pop("monitor_port"), emit)
        register(Monitored(observer, **cfg))
    else:
        register(make(**cfg))
    if os.environ.get("KVLAB_TRACE"):
        install(os.environ["KVLAB_TRACE"])
    from lmcache.cli.main import main as cli

    with observer if observer is not None else nullcontext():
        cli()


if __name__ == "__main__":
    main()
