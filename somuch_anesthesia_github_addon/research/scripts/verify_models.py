"""Check original SB3 checkpoint hashes and metadata without deserializing pickle."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def main():
    manifest = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
    for name, entry in manifest.items():
        path = ROOT / entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], f"{name}: hash mismatch"
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None, f"{name}: corrupted archive"
            d = json.loads(z.read("data"))
            assert d["num_timesteps"] == 700416 and d["seed"] == 0
            assert d["observation_space"]["_shape"] == [18]
            assert d["action_space"]["_shape"] == [2]
            assert z.read("_stable_baselines3_version").decode().strip() == "2.7.1"
            assert {"policy.pth", "policy.optimizer.pth"}.issubset(z.namelist())
        print(f"PASS {name}: 700416 steps, 18 observations, 2 actions; SHA-256 verified")

if __name__ == "__main__":
    main()
