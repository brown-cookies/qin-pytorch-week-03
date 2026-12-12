import hashlib
import json
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

cfg = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["reproduce"]

ckpt = Path(cfg["checkpoint_path"])
ckpt.parent.mkdir(parents=True, exist_ok=True)
urllib.request.urlretrieve(cfg["checkpoint_url"], ckpt)

digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
if digest != "e3a9c558e07051be7984825c1a619e1522629c13205779e1d247925f2ae9f405":
    sys.exit(f"checkpoint hash mismatch: {digest}")

cmd = [sys.executable] + [
    a.replace("{checkpoint}", str(ckpt)).replace(
        "{metrics_out}", "metrics.json")
    for a in cfg["evaluate"]
]
subprocess.run(cmd, check=True)

got = json.loads(Path("metrics.json").read_text())[cfg["metric_name"]]
diff = abs(got - cfg["metric_value"])
print(f"measured {got:.4f} claimed {cfg['metric_value']:.4f} diff {diff:.4f}")
sys.exit(0 if diff <= cfg["tolerance"] else 1)
