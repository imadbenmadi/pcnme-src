"""Stop everything PCNME runs on this machine: containers, networks, entry points, ports (docs/CODE.md).

uv run python stop_all.py [--images] [--volumes] [--dry-run]
"""

from pcnme.pipeline.stop import main

if __name__ == "__main__":
    raise SystemExit(main())
