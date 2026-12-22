"""Restore the calibration statistics used in the published measurements."""
from pathlib import Path
from hashlib import sha256

folder = Path(__file__).resolve().parents[1] / "imatrix"
target = folder / "imatrix.gguf"
expected = "3e12b6e60a31954943a986ec8f1cff3d4c22d678b3e7909460b11e5509a3ec37"
if not target.exists():
    data = b"".join((folder / f"calibration.part{i}").read_bytes() for i in range(1, 4))
    if sha256(data).hexdigest() != expected:
        raise SystemExit("Check calibration.part1 through calibration.part3")
    with target.open("xb") as f:
        f.write(data)
if sha256(target.read_bytes()).hexdigest() != expected:
    raise SystemExit("Unexpected imatrix.gguf hash. Existing file preserved.")
print(expected, target.name)
