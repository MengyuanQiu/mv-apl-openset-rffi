from __future__ import annotations

import sys


MINIMUM = (3, 8)


def main() -> None:
    current = sys.version_info[:3]
    if current < MINIMUM:
        required = ".".join(str(value) for value in MINIMUM)
        actual = ".".join(str(value) for value in current)
        raise SystemExit(f"Python {required}+ is required; current interpreter is {actual}.")
    print("Python compatibility check: PASS (" + ".".join(str(value) for value in current) + ")")


if __name__ == "__main__":
    main()
