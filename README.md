# Unveil

Unveil is a desktop program for cleaning, reviewing, developing and colouring **infrared photos and videos**. It was made for a full-spectrum (IR-converted) Nikon D90, and also works with other cameras' RAW, JPEG, TIFF and video files. It runs on Windows 10/11 and Linux (Fedora, Debian/Ubuntu) with Python 3.10 or newer.

## What it does

| Tab | What's there |
|---|---|
| **Library** | Folder tree and thumbnails, ratings, colour labels, filter tags (720nm, 590nm, full spectrum, UV, ...), import from a memory card, similar-photo finder, Clean / Develop selected photos. |
| **Clean** | Hot-pixel removal with a per-camera map (always-hot and sometimes-hot photosites), per-photo detection at high ISO, cleaning queue, output as TIFF and DNG. |
| **Review** | Blur check with per-camera models you can train, bursts, face focus check, spot check. |
| **Develop** | RAW development (its own engine or Darktable in the background), infrared looks (Aerochrome, Kolari IR Chrome / Candy Chrome, NDVI, night sky and nebula, film looks, UV), white balance, tone, masks and brushes, spots and dust removal, lens correction, crop, noise reduction. Send to GIMP and back. |
| **Combine** | Night burst merge (align and average hand-held shots, optional 1.5x/2x drizzle, no AI), HDR, panorama, night-sky stacking with darks and flats, UV + visible / bee view / tricolour blends. |
| **Settings** | Outside programs (Darktable, GIMP, ffmpeg), graphics card, data folder, self-test, desktop notifications, hot-pixel map training from your own photos. |

## Install

**Windows:** download the repository (Code > Download ZIP), unzip it anywhere, and double-click `Install.bat`. It finds or installs Python, installs the libraries in `requirements.txt`, offers ffmpeg, Darktable and GIMP (all optional), and makes Start menu and desktop shortcuts. Then start Unveil from the shortcut or `Start_Unveil.bat`.

**Linux:** in a terminal in this folder, run `bash install.sh` (see [README-Linux.md](README-Linux.md)).

`README.txt` is the full user guide, with what's new in each version.

## Files

- `Unveil.pyw`: starts the program. `unveil/` holds the windows and tabs.
- `ir_*.py`: the engines (hot-pixel cleaning, colour, blur check, burst merge, lens, noise, tone, astro, NDVI, film, map training, ...). `ir_hotpixel_fix.py` also works from the command line.
- `hotpixels_D90.npz`: the D90's hot-pixel map.
- `Models/`: the face model used by the blur check, and starting blur models.
- `tests/run_tests.py`: the self-test (`Run_tests.bat`). It doesn't touch your photos or settings.

Your settings, looks, queue, blur models and remembered edits live in `%APPDATA%\IR Hotpixel Cleaner` (Linux: `~/.config/ir-hotpixel-cleaner`), not in this folder. No photos are stored in this repository.

## Versions

Every release is a tagged commit, starting with the Tk program it grew out of (`v0.9-tk`) and going up to the latest Unveil release. See the repository's tags, or `git log` for what changed in each.

## Licence

Unveil is free software under the GNU General Public License v3.0; see [LICENSE](LICENSE).

## Third-party parts

- `Models/face_detection_yunet_2023mar.onnx`: YuNet face detector from [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (MIT licence).
- The Photoshop action packs Unveil can read (Kolari Vision, Rob Shea) aren't included; see [Actions/README.md](Actions/README.md).
- Lens and noise profiles come from a local Darktable install (lensfun, noiseprofiles.json), when present.
