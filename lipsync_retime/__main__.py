"""Allow running via `python -m lipsync_retime`."""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
