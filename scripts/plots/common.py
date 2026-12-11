import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def load_rows(filename):
    with (RESULTS / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_figure(figure, filename):
    FIGURES.mkdir(parents=True, exist_ok=True)
    output = FIGURES / filename
    figure.savefig(output, dpi=160, bbox_inches="tight")
    return output
