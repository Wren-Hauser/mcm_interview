from pathlib import Path

SAMPLE = Path(__file__).parents[1] / "src" / "algoseek_pipeline" / "sample_data.csv"


def corrupt(data: bytes, row: int, col: str, value: str) -> bytes:
    """Replace one cell (row 1 = first data row) of a CSV."""
    lines = data.decode().splitlines()
    header = lines[0].split(",")
    cells = lines[row].split(",")
    cells[header.index(col)] = value
    lines[row] = ",".join(cells)
    return ("\n".join(lines) + "\n").encode()
