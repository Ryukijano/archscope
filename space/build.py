"""Assemble the Space's files in dist/space: this folder, the archscope package and the Ora adapter.

python space/build.py            # then upload dist/space, or run it: cd dist/space && python app.py
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "space"


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    ignore = shutil.ignore_patterns("__pycache__", "build.py")
    shutil.copytree(ROOT / "space", OUT, ignore=ignore)
    shutil.copytree(ROOT / "archscope", OUT / "archscope", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "examples" / "ora_yam" / "policy.py", OUT / "ora_policy.py")
    shutil.copy(ROOT / "LICENSE", OUT / "LICENSE")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
