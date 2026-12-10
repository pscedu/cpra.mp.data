#!/usr/bin/env python3
"""
Convert the State's annual Sentinel-2 composite (29MP_Coastwide_CIR_Composite_<year>.tif) into
basemap imagery:

\b
  <stem>_rgb_cog.tif   8-bit RGB Cloud Optimized GeoTIFF in the source CRS (EPSG:26915), JPEG
                       compressed with a nodata mask, for print maps, exports, and QGIS
  <stem>_rgb.pmtiles   256 px WebP raster tiles in Web Mercator, with transparent nodata, for
                       web maps

The source holds Float32 surface reflectance x 10000 in bands 1-4 (R, G, B, NIR); only R, G,
and B are used. It has two nodata values: the declared 3.4e38 and an undeclared -32768 that
also throws off the stored band statistics (and so QGIS's default stretch). A pixel is
nodata if any of R, G, or B holds either one.

Every band gets the same stretch, which keeps the band ratios (marsh stays green):

\b
    v' = clip((v - 220) / 1400, 0, 1) ** 0.65
then saturation x1.2 around Rec. 709 luminance. A per-band black point turns marsh purple
and a per-band percentile stretch gives strong color casts; see
scratch/digital_plan/imagery/README.md for the comparison.

Data credit: "Contains modified Copernicus Sentinel data <year>".
"""

import tempfile
import time
from pathlib import Path

import click
import numpy as np
import rasterio
import rasterio.shutil
from pmtiles.convert import mbtiles_to_pmtiles
from rasterio.enums import Resampling
from rasterio.windows import Window

BLACK_POINT = 220.0
RANGE = 1400.0
GAMMA = 0.65
SATURATION = 1.2
REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)[:, None, None]
DECLARED_NODATA_MIN = 1e38
UNDECLARED_NODATA = -32768

STRIP_ROWS = 256

# The MBTiles driver writes the zoom closest to the source resolution (z14 for the 10 m
# composite); these factors add z13 down to z6.
OVERVIEW_FACTORS = [2, 4, 8, 16, 32, 64, 128, 256]


def stretch(rgb: np.ndarray) -> np.ndarray:
    """Float reflectance (3, rows, cols) -> uint8 RGB."""
    x = np.clip((rgb - BLACK_POINT) / RANGE, 0, 1) ** GAMMA
    lum = (x * REC709).sum(axis=0)
    x = np.clip(lum + SATURATION * (x - lum), 0, 1)
    return (x * 255 + 0.5).astype(np.uint8)


def write_rgba(src_path: Path, rgba_path: Path):
    """Stretch the composite strip by strip into a tiled RGBA GeoTIFF in the source CRS."""
    with rasterio.open(src_path) as src:
        profile = {
            "driver": "GTiff",
            "width": src.width,
            "height": src.height,
            "count": 4,
            "dtype": "uint8",
            "crs": src.crs,
            "transform": src.transform,
            "photometric": "RGB",
            "alpha": "YES",
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "zstd",
            "bigtiff": "IF_SAFER",
        }
        with rasterio.open(rgba_path, "w", **profile) as dst:
            for row in range(0, src.height, STRIP_ROWS):
                window = Window(0, row, src.width, min(STRIP_ROWS, src.height - row))
                rgb = src.read([1, 2, 3], window=window)
                nodata = ((rgb > DECLARED_NODATA_MIN) | (rgb == UNDECLARED_NODATA)).any(axis=0)
                out = stretch(rgb)
                out[:, nodata] = 0
                dst.write(out, [1, 2, 3], window=window)
                dst.write(np.where(nodata, 0, 255).astype(np.uint8), 4, window=window)


def write_cog(rgba_path: Path, cog_path: Path):
    """JPEG COG in the source CRS. The COG driver turns the alpha band into a mask, since
    JPEG can't carry one."""
    rasterio.shutil.copy(
        rgba_path,
        cog_path,
        driver="COG",
        COMPRESS="JPEG",
        QUALITY=85,
        BLOCKSIZE=512,
        RESAMPLING="AVERAGE",
        OVERVIEW_RESAMPLING="AVERAGE",
        BIGTIFF="IF_SAFER",
    )


def write_pmtiles(rgba_path: Path, mbtiles_path: Path, pmtiles_path: Path):
    """WebP PMTiles pyramid by way of MBTiles; the MBTiles driver warps to EPSG:3857."""
    rasterio.shutil.copy(
        rgba_path, mbtiles_path, driver="MBTILES", TILE_FORMAT="WEBP", QUALITY=85, RESAMPLING="BILINEAR"
    )
    with rasterio.open(mbtiles_path, "r+") as ds:
        ds.build_overviews(OVERVIEW_FACTORS, Resampling.average)
    pmtiles_path.unlink(missing_ok=True)
    mbtiles_to_pmtiles(str(mbtiles_path), str(pmtiles_path), None)


@click.command(help=__doc__)
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="output directory  [default: the source's directory]",
)
def main(source, output):
    output = output or source.parent
    output.mkdir(parents=True, exist_ok=True)
    stem = source.stem
    cog_path = output / f"{stem}_rgb_cog.tif"
    pmtiles_path = output / f"{stem}_rgb.pmtiles"

    with tempfile.TemporaryDirectory(prefix="sentinel2_", dir=output) as tmp, rasterio.Env(GDAL_CACHEMAX=512):
        rgba_path = Path(tmp) / "rgba.tif"
        for label, step in [
            ("Stretching to RGBA", lambda: write_rgba(source, rgba_path)),
            (f"Writing {cog_path}", lambda: write_cog(rgba_path, cog_path)),
            (f"Writing {pmtiles_path}", lambda: write_pmtiles(rgba_path, Path(tmp) / "tiles.mbtiles", pmtiles_path)),
        ]:
            print(f"{label}...", flush=True)
            start = time.monotonic()
            step()
            print(f"  {time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
