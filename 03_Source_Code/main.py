"""One entry point for the whole pipeline.

    python main.py download     # fetch the dataset samples (needs internet)
    python main.py index        # build the csv index + leaf-aware split
    python main.py train        # train baseline + strong-augmentation models
    python main.py eval         # extract features, compute metrics, draw graphs
    python main.py test         # unit tests of the from-scratch algorithms
    python main.py app          # launch the Streamlit demo
    python main.py all          # download -> index -> train -> eval
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("download", "all"):
        run("download_data.py")
    if step in ("index", "all"):
        run("preprocessing.py")
    if step in ("train", "all"):
        run("training.py", "--name", "baseline")
        run("training.py", "--name", "strong", "--strong")
    if step in ("eval", "all"):
        run("evaluation.py", "--models", "baseline", "strong")
    if step == "test":
        run("test_algorithms.py")
    if step == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], cwd=HERE, check=True)
    if step not in ("download", "index", "train", "eval", "all", "test", "app"):
        print(__doc__)


if __name__ == "__main__":
    main()
