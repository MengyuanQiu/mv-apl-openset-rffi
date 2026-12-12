from __future__ import annotations

import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "project_code_v1.sha256"
EXCLUDED_PARTS = {"artifacts", "__pycache__", ".git"}
EXCLUDED_NAMES = {OUTPUT.name}


def main() -> None:
    lines: list[str] = []
    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file() or EXCLUDED_PARTS.intersection(path.parts) or path.name in EXCLUDED_NAMES:
            continue
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {relative}")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"Wrote {len(lines)} checksums to {OUTPUT.name}")


if __name__ == "__main__":
    main()
