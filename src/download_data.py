"""Download the Rain in Australia dataset (weatherAUS.csv) and verify its checksum."""
import hashlib
import pathlib
import urllib.request

URL = "https://raw.githubusercontent.com/amankharwal/Website-data/master/weatherAUS.csv"
SHA256 = "a4f2b071196fef2a06849899187ff91dbcb097baf573e49391f0b75692fecb2b"
DEST = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "weatherAUS.csv"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        urllib.request.urlretrieve(URL, DEST)
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"Checksum mismatch for {DEST}: {digest}")
    print(f"OK: {DEST}")


if __name__ == "__main__":
    main()
