# Camera-Based Part Measurement System

A live machine-vision tool that measures metal parts placed in front of a camera and shows their dimensions in **millimetres**. Built with Python, OpenCV and Tkinter. It supports a Daheng Galaxy industrial camera, any USB webcam, or a synthetic test source when no camera is connected.

<p align="center">
  <img src="docs/arayuz.png" alt="Measuring a ring" width="520">
</p>

## What it measures

Only two part types are processed; everything else is ignored on purpose.

| Part | Output |
|---|---|
| **Ring** (circle with a hole) | outer diameter + inner diameter |
| **Rectangle with a round hole** | 4 corner markers + hole diameter |
| Anything else (triangle, hex nut, irregular shape) | nothing: no drawing, no text, no measurement |

All results are drawn on the live image in green.

<p align="center">
  <img src="docs/sekil_filtresi.png" alt="Shape filter: ring and rectangle measured, triangle ignored" width="520">
</p>

## How it works

1. **Capture**: grayscale frames with auto exposure and auto gain off (Bayer data is converted straight to gray on the Galaxy camera)
2. **Plane correction** (optional): a chessboard calibration removes lens distortion, perspective and camera tilt in one step
3. **Work area**: finds the white measuring surface and crops to it, so dark borders are not taken as objects
4. **Binary mask**: Gaussian blur → Otsu threshold (with an adjustable offset) → morphological open/close
5. **Contours**: `RETR_CCOMP` hierarchy, so the outer edge of a part and the hole inside it are found separately
6. **Shape check**: candidates are picked by fill ratio, then verified:
   - circle: ellipse deviation ≤ 0.018 (a hex nut fails this check)
   - rectangle: fill ratio ≥ 0.88, exactly 4 convex corners
7. **Measurement**: `fitEllipse` for circles, `minAreaRect` for rectangles, then conversion from pixels to mm

A full flow diagram is in [docs/akis.svg](docs/akis.svg).

## Installation

Requires Python 3.9+.

```bash
pip install -r requirements.txt
```

For the Daheng Galaxy camera, also install the Galaxy SDK and its Python package `gxipy` from the manufacturer. Without it the program falls back to a USB webcam.

## Usage

```bash
python parca_olcum.py
```

Press **Baslat** to start live measurement and **Durdur** to stop. `Esc` leaves full-screen mode.

### Calibration

The camera sees pixels, not millimetres, so the scale has to be learned once for each setup.

**Option A: plane calibration with a chessboard (recommended, more accurate)**

```bash
python parca_olcum.py --satranc desen.png          # create a printable pattern
python parca_olcum.py --lens-kalibre 6             # 6 = size of one square in mm
```

Print the pattern at 100 % scale, check one square with a caliper, lay it flat on the measuring surface and run `--lens-kalibre`. The result is saved to `lens.json`. A ready-made pattern (12×9 inner corners, 6 mm squares) is in [docs/satranc_deseni.png](docs/satranc_deseni.png).

**Option B: simple scale calibration with a reference part**

```bash
python parca_olcum.py --kalibre 50                 # 50 = known size of the reference part in mm
```

The result is saved to `kalibrasyon.json`.

### Command-line options

| Option | Description |
|---|---|
| `--kamera oto\|galaxy\|usb\|test` | Camera source (default `oto`: Galaxy → USB → synthetic) |
| `--kalibre [MM]` | Scale calibration with a reference part |
| `--lens-kalibre KARE_MM` | Chessboard plane calibration |
| `--satranc FILE.png` | Generate a printable chessboard pattern |
| `--kare-mm MM` | Square size for `--satranc` (default 6) |
| `--ic-kose NxM` | Chessboard inner corners (default 12x9) |
| `--pozlama US` | Exposure time in microseconds |
| `--kazanc DB` | Gain in dB (keep low for measurement) |
| `--bin N` | N×N binning, use 2 if the image is slow |
| `--esik N` | Offset added to the Otsu threshold, for edge compensation. **Recalibrate after changing it.** |
| `--alan X,Y,W,H` | Set the measuring area manually |
| `--tum-kare` | Disable work-area cropping, use the full frame |
| `--pencere` | Windowed instead of full screen |
| `--bilgi` | Print camera diagnostics and exit |

## Notes

- The interface and code comments are in Turkish.
- Measurement accuracy depends on the physical setup: even backlighting or a white surface, a fixed camera height and a lens with low distortion.
