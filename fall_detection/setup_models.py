"""Download the pose checkpoints needed by video and live monitoring."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

MODEL_DIR = Path(__file__).resolve().parents[1] / "artifacts"
BASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
MODELS = {
    "yolo11l-pose.pt": "61921abe1f2ed930bf28328a16b3162278cdb239a1e8280b6ac827119f13cee0",
    "yolo11n-pose.pt": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in MODELS.items():
        target = MODEL_DIR / name
        if target.is_file() and checksum(target) == expected:
            print(f"Verified {target}")
            continue
        temporary = target.with_suffix(".download")
        print(f"Downloading {name} ...", flush=True)
        try:
            with urlopen(BASE_URL + name, timeout=120) as response, temporary.open("wb") as output:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    output.write(chunk)
            if checksum(temporary) != expected:
                raise ValueError(f"Checksum mismatch for {name}; download again.")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Verified {target}")


if __name__ == "__main__":
    main()
