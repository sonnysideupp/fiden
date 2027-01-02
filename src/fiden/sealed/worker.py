"""`python -m fiden.sealed.worker`: the sealed gate's own process (see `fiden.sealed.gate`)."""

from __future__ import annotations

import sys

from fiden.sealed.gate import main

if __name__ == "__main__":
    sys.exit(main())
