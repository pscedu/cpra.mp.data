import subprocess
import sys
import tempfile
from pathlib import Path

from cpra.mp.data.config import GRIDS_PATH

TILES_PATH = Path("tiles")
TIPPECANOE_PATH = Path(sys.executable).parent / "tippecanoe"


def generate_tiles(grids=None):
    """Tile every grid in `GRIDS_PATH`, or only those named in `grids`."""
    TILES_PATH.mkdir(exist_ok=True)
    fgb_paths = [GRIDS_PATH / f"{grid}.fgb" for grid in grids] if grids else GRIDS_PATH.glob("*.fgb")
    with tempfile.TemporaryDirectory() as temp_dir:
        dest_path = Path(temp_dir)
        for fgb_path in fgb_paths:
            boundary_path = dest_path / "boundary.fgb"
            label_path = dest_path / "label.fgb"
            tiles_path = TILES_PATH / f"{fgb_path.stem}.pmtiles"
            cmds = [
                [
                    "ogr2ogr",
                    "-nln",
                    "boundary",
                    "-t_srs",
                    "EPSG:4326",
                    str(boundary_path.absolute()),
                    str(fgb_path.absolute()),
                ],
                [
                    "ogr2ogr",
                    "-nln",
                    "label",
                    "-sql",
                    f"select id, label, st_pointonsurface(geometry) as geometry from {fgb_path.stem}",
                    "-dialect",
                    "sqlite",
                    "-t_srs",
                    "EPSG:4326",
                    str(label_path.absolute()),
                    str(fgb_path.absolute()),
                ],
                [
                    str(TIPPECANOE_PATH.absolute()),
                    "--force",
                    "-zg",
                    "-o",
                    str(tiles_path.absolute()),
                    # Merge the densest cells into nearby ones, rather than dropping
                    # them, where a low-zoom tile has too many: a merged cell takes the
                    # surviving cell's id, and so its value, much like nearest-neighbor
                    # resampling. Dropping them left dense areas (New Orleans' CLARA
                    # grid cells) blank when zoomed out.
                    "--coalesce-densest-as-needed",
                    "--use-attribute-for-id=id",
                    "--convert-stringified-ids-to-numbers",
                    "-L",
                    f"boundary:{boundary_path.absolute()!s}",
                    "-L",
                    f"label:{label_path.absolute()!s}",
                ],
            ]

            for cmd in cmds:
                result = subprocess.run(cmd, stderr=subprocess.PIPE, check=False)
                if result.returncode:
                    if result.stderr:
                        print(result.stderr, file=sys.stderr)
                    sys.exit(result.returncode)


if __name__ == "__main__":
    generate_tiles(sys.argv[1:])
