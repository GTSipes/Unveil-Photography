# Unveil on Linux (Fedora)

Unveil cleans hot pixels from Nikon D90 infrared photos and videos, flags blurry
photos for review, colours them (Aerochrome film map, channel swaps, Photoshop
actions, UV looks), keeps a Library (filter tags, ratings, card import), develops
RAWs with Darktable, combines UV/visible/IR frames and hands photos to GIMP and
back - the same program as on Windows.

## Install

1. Copy this whole folder to the Linux PC (or unpack `Unveil-Linux.tar.gz`).
2. Open a terminal in the folder and run:

   ```
   bash install.sh
   ```

   It asks for your password only if `ffmpeg-free`, `xcb-util-cursor` or
   `libxkbcommon-x11` still need to be installed with `dnf`. Everything else goes
   into your home folder (the first install downloads Qt, about 200 MB):

   | What | Where |
   |---|---|
   | Program, hot-pixel map, action packs, Python packages | `~/.local/share/unveil` |
   | Settings, queue, saved looks, blur models, thumbnails, logs | `~/.config/ir-hotpixel-cleaner` |
   | Menu entry | `~/.local/share/applications/unveil.desktop` |
   | Commands | `unveil` (the program), `ir-hotpixel-fix` (command line), `unveil-self-test` |

3. Start **Unveil** from the applications menu, or run `unveil` (you can pass photos
   or a folder: `unveil ~/Pictures/IR/DSC_0228.NEF`).

Run `bash install.sh` again to update; your previous hot-pixel map is kept as a backup
if it differs. `bash uninstall.sh` removes Unveil (`--all` also removes settings).

## Notes

- **Old IR Hotpixel Cleaner**: if it's installed, it keeps working and shares the same
  settings, queue and saved looks. Remove it with its own `uninstall.sh` when you're ready.
- **Settings start fresh** on a new PC: Windows paths (`C:/...`) don't exist on Linux,
  so set the input/output folders once in Clean. The cleaned-files history lives in each
  output folder, so "Skip files that already have a cleaned copy" works across systems.
- **Wayland and X11** both work (Qt 6). Fractional scaling is handled by Qt.
- **Deleting in Review** sends cleaned copies to the desktop Trash; originals are never touched.
- **MP4 videos**: Fedora's `ffmpeg-free` has no x264, so MP4s are written with OpenH264.
  The D90's own AVI clips are not affected. For x264, enable RPM Fusion and run
  `sudo dnf swap ffmpeg-free ffmpeg --allowerasing`.
- **Darktable / GIMP** are optional. Unveil finds `darktable-cli` and `gimp` on the PATH
  (`sudo dnf install darktable gimp`). Use the distribution packages: the Flatpak
  versions can't be started with a file path from Unveil.
- **GIMP plugin**: Settings > Install GIMP plugin puts "File > Send back to Unveil" into
  `~/.config/GIMP/<version>/plug-ins/unveil_return/`. GIMP 3 needs its Python support
  (`gimp-python` is part of Fedora's `gimp` package).
- **Memory cards** are looked for under `/run/media/<you>/` (where Fedora mounts them).
- **Self-test**: run `unveil-self-test` (or Settings > Run self-test) after installing;
  about a minute, made-up test pictures only.
- **Graphics card** (Settings > Speed, optional): needs an OpenCL driver. On Fedora:
  `sudo dnf install mesa-libOpenCL` (AMD/Intel, "rusticl") or the NVIDIA driver from
  RPM Fusion. Without one the option is greyed out and everything runs on the processor.

## Command line

```
ir-hotpixel-fix fix ~/Pictures/D90 --out ~/Pictures/D90-clean \
    --map ~/.local/share/unveil/hotpixels_D90.npz \
    --recursive --skip-existing --raw-output tif+dng --raw-wb 590
ir-hotpixel-fix --help
```

## Self-test

```
unveil-self-test
unveil-self-test --raw ~/Pictures/D90/DSC_0001.NEF
```

Checks the engines and Unveil's logic on made-up images in a temporary folder (your photos
and settings aren't touched); `--raw` also develops one photo with Darktable (read only).

## If something goes wrong

- Settings > Logs opens `~/.config/ir-hotpixel-cleaner/logs`; send the newest `app_*.log`
  (and any `*.crash.txt`).
- Starting from a terminal (`unveil`) shows Qt's own messages. "Could not load the Qt
  platform plugin xcb" means `xcb-util-cursor` is missing: `sudo dnf install xcb-util-cursor`.
- If PySide6 or rawpy fails to install, the newest Fedora Python may be too new for them
  yet: `sudo dnf install python3.13 && PYTHON=python3.13 bash install.sh`
