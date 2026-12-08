"""Create a tabular-only import surface for the pinned upstream distribution."""
import shutil
import subprocess
from pathlib import Path
import os
home = Path(os.environ["TABPE_WORK"]).resolve()
repo = home / "DPSDA"
assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == "82c1fa64d86e6410577daea236692bd96c11a330"
dst = home / "runtime/pe"
shutil.copytree(repo / "pe", dst, dirs_exist_ok=True)
for folder in ("api", "embedding", "data"):
    path = dst / folder / "__init__.py"
    lines = [s for s in path.read_text().splitlines() if s.startswith("from ") and ".image" not in s and ".text" not in s]
    path.write_text("\n".join(lines) + "\n")
(dst / "__init__.py").write_text("")
