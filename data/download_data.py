"""Download all four UCI datasets required by the pipeline."""
import pathlib
import urllib.request

URLS = {
    "breast-cancer-wisconsin.data": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases"
        "/breast-cancer-wisconsin/breast-cancer-wisconsin.data"
    ),
    "car.data": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
    ),
    "abalone.data": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
    ),
    "machine.data": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases"
        "/cpu-performance/machine.data"
    ),
}

DATA_DIR = pathlib.Path(__file__).parent


def download_all() -> None:
    for filename, url in URLS.items():
        dest = DATA_DIR / filename
        if dest.exists():
            print(f"  {filename} already present, skipping.")
            continue
        print(f"  Downloading {filename} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"  Saved to {dest}")
    print("All datasets ready.")


if __name__ == "__main__":
    download_all()
