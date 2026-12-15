Unveil 1.5.4 - clean, review, develop and colour infrared photos and videos
=========================================================================
Made for a full-spectrum Nikon D90 (also handles other cameras' RAW, JPEG,
TIFF and video files).

Setting up on a computer (Windows 10/11)
  1. Copy this whole Unveil folder anywhere you like (e.g. Documents\Unveil).
  2. Double-click Install.bat. It:
       - finds Python 3.10+ or offers to install Python 3.13 (with winget),
       - installs the libraries Unveil needs (requirements.txt),
       - offers ffmpeg (videos with sound), Darktable and GIMP (all optional),
       - makes Start menu / desktop shortcuts called Unveil,
       - checks that everything loads.
  3. Start Unveil from the shortcut, or double-click Start_Unveil.bat.
  Run Install.bat again whenever you like (after moving the folder, to update
  the libraries, or to add the optional programs later).

Setting up on Linux (Fedora, also Debian/Ubuntu)
  In a terminal in this folder:  bash install.sh   (see README-Linux.md)

New in 1.6.5
  - Desktop notifications when long work finishes: cleaning (one set or the queue,
    with the blur-check result if it ran), Review's blur check, and hot-pixel map
    training. Clicking the notification brings Unveil to the front, and the taskbar
    button flashes too. Settings > Notifications: turn them off, set how long work
    must take before it notifies (default 30 s), only notify when Unveil isn't the
    window in front, and send a test notification.

New in 1.6.4
  - Settings > Hot-pixel map training: Unveil can keep the hot-pixel map up to date
    from your own RAW photos. "Learn from new photos" reads the photos in the chosen
    folders that it hasn't read before (they are never changed), notes their hot
    photosites, and suggests additions: only spots that keep coming back across
    several shooting sessions, and only if the suggestion also holds up on photos it
    didn't learn from. "Update the map" adds them (a backup of the old map is kept;
    "Undo last update" puts it back). Lens-cap shots at high ISO help most.

New in 1.6.3
  - A start-up window appears as soon as Unveil is launched, with a progress bar
    and a line saying what is loading (numpy and OpenCV, the cleaning engine, the
    colour engine, each tab, the GIMP link). It closes when the main window opens.
    How long each part took is written to the log.

New in 1.6.2
  - Library tab: right-click a selection of photos to set the filter for all of
    them at once (Hoya R72 / 720nm, Full spectrum, ...). The filter also sets the
    RAW white balance used when they are cleaned. A tick shows the filter they
    share; a note shows if the selection has mixed filters. Right-clicking a photo
    outside the selection picks just that photo.

New in 1.6.1
  - Library tab: after "Import from card...", the folder list on the left is read
    again from disk, so new camera folders (e.g. 106NCD90) appear right away, open
    and selected, with the folders you had open kept open. This also happens if an
    import stops part-way. If you import outside the Library folder, the Library
    folder moves up to the import folder's parent so the new photos can be seen.

New in 1.6
  - Combine tab > Night burst: several hand-held RAW shots of one scene, taken one
    after another at the same settings, become one cleaner photo. They are lined up
    on the sharpest shot (to about a tenth of a pixel) and averaged, so noise falls
    about as the square root of the number of shots without the smoothing of noise
    reduction. Moving people, cars and leaves come from the sharpest shot instead of
    ghosting; a shot of something else is left out.
    Size: Same size, 1.5x or 2x larger. The larger sizes place every red, green and
    blue photosite of every shot on a finer grid where the hand shake put it
    ("drizzle", as used for Hubble and phone night modes): real detail, nothing
    invented, no AI. Best with 8-16 shots; with few shots the colour comes from the
    same-size merge.
  - Noise reduction "High quality (slower)" (Clean tab, and after a night burst):
    non-local means for brightness. Cleaner than Normal at high ISO and keeps fine
    texture; about 5x slower.
  - Night-sky stacking: frames are no longer noise-reduced before stacking (the
    averaging does that better); the stack gets light noise reduction at the end.
  - Very large results are noise-reduced in overlapping bands (memory stays modest).

New in 1.5.5
  - Develop is quicker: the preview is worked out on several cores at once (in
    bands, as saving already was), and the per-pixel colour steps behind many
    looks (tone tables, curves, Selective Color, Black & White, Color Balance,
    the Aerochrome film map, Color/Luminosity blends) were rewritten with
    OpenCV. Same pictures as before (differences are rounding-level).
  - Fixed: looks with Hue/Saturation colour ranges could show a thin line every
    few hundred rows in saved photos (where the photo was split into bands).
  - Blur check: strong high-ISO grain no longer counts as fine detail, so a soft
    but grainy photo isn't called sharp. Older results for ISO 1600+ photos are
    re-checked quietly after Unveil starts (Keep/Delete choices are kept).

New in 1.5.4
  - Blur-check results from before faces were looked for on the upright photo
    are brought up to date quietly after Unveil starts: landscape photos just
    get a mark, portrait RAWs have their faces measured again.
  - Linux package brought up to date (its installer also copied too few files).

New in 1.5.3
  - Settings > Speed > "Use the graphics card where it's quicker": the
    edge-aware smoothing behind Develop's detail and mask tools runs on the
    graphics card (about 7x quicker for that step). Off unless you turn it on.
  - Cleaning decides by itself how many photos to do at once and how many
    cores each gets (from the computer's cores and free memory), so the
    "Parallel files" setting is gone; so is "Photos at a time" in Develop
    selected.

New in 1.5.1
  - Cleaning RAWs is faster (about a third less time per photo), and 16-bit
    TIFFs are written quicker and about 25% smaller (Deflate compression,
    which every editor reads). Opening RAWs in Develop is faster too.
  - The crash recorder no longer fills the log folder with harmless Windows
    notices, and old crash records are tidied away with old logs.

New in 1.5
  - Brush masks: Develop > Local adjustments > "+ Brush" - paint where an
    adjustment applies ([ ] size, right-click or X to erase, Ctrl+Z undo).
  - Combine: HDR merge of bracketed exposures, and Panorama (camera turned, or
    flat scans / mosaics). Night-sky stacking takes dark and flat frames.
  - Library > Similar photos: finds bursts and near-duplicates, marks the
    sharpest, and can rate the rest "rejected" (nothing is deleted).
  - Develop selected: JPEG quality, smaller sizes (e.g. 2048 px for the web),
    several photos at a time (Darktable runs in parallel). Develop > "Apply to
    more photos...". Videos: "Start here" / "End here" to save part of a clip.
  - NDVI saves get their colour scale as <name>_legend.png.
  - Smoother slider dragging on heavy looks; film grain and Aerochrome faster;
    black or tiny photos no longer trip up the Aerochrome looks.

New in 1.4
  - Night sky: Combine > Stack night-sky frames (lined up by their stars,
    satellite and plane trails removed); Develop looks "Night sky ..." (gradient
    removal, star colour, arcsinh stretch, green removal, smaller stars) and
    "Nebula ..." (HOO, Foraxx, gold-blue for dual-band filters; H-alpha mono).
  - NDVI plant-health maps for blue + IR and red + IR filters.
  - Looks for Kolari IR Chrome and Candy Chrome, and Soft/Deep Pink and Deep Gold
    foliage for 550-665nm filters; "Aerochrome by white balance" (1.3.1).
  - Film looks (1.4.1): LomoChrome Purple (ISO 100 / 400), Turquoise, Metropolis,
    Kodak Portra 400, Ektar 100, Gold 200, Fuji Velvia 50, CineStill 800T
    (with halation), Ilford HP5 and Kodak Tri-X black and white, with film grain.
  - New filter tags: 550nm, IR Chrome, Candy Chrome, Blue + IR, Red + IR,
    H-alpha, dual-band.

What's in this folder
  Install.bat           Windows setup (see above)          install.sh / uninstall.sh  Linux
  Start_Unveil.bat      start Unveil (no console window)
  Run_Unveil_debug.bat  start Unveil with a console log (unveil_console.log) for problems
  Run_tests.bat         self-test (about a minute; photos and settings untouched)
  Unveil.pyw            the program            unveil\  its windows and tabs
  ir_hotpixel_fix.py    hot-pixel cleaning engine (also works from the command line)
  ir_color.py           colour engine: looks, Aerochrome film map, Photoshop actions
  ir_astro.py           night sky: star alignment, stacking, astro Develop steps
  ir_ndvi.py            NDVI plant-health maps
  ir_film.py            film looks: colour shifts, grain, halation
  ir_focus.py           blur check and per-camera blur models
  hotpixels_D90.npz     the D90's hot-pixel map
  Models\               face model (blur check) and starting blur models (Models\blur)
  Actions\              free Photoshop action packs (Kolari, Rob Shea) for Develop
  setup\                the installer's helper (install_unveil.py)
  requirements.txt      the Python libraries

Your settings and data
  Settings, looks, the cleaning queue, blur models and your Keep/Delete answers,
  remembered Develop settings and thumbnails live in %APPDATA%\IR Hotpixel Cleaner
  (Linux: ~/.config/ir-hotpixel-cleaner), not in this folder. A new computer starts
  with the blur models shipped in Models\blur. To bring everything across, copy that
  data folder to the same place on the new computer (Unveil closed). Ratings and
  colour labels are in .xmp files next to your photos, so they travel with them.

Tabs (hover over a tab for a reminder)
  Library   browse folders; cleaned / blurry / edited status; filter tags, ratings,
            labels; import from a memory card; Clean selected; Develop selected
  Clean     remove hot pixels into the output folder (photos and videos); queue; watch
  Review    blur check, missed focus, soft burst frames; Keep/Delete; train per camera
  Develop   colour a photo or video; highlight roll-off + tone equalizer; lens
            correction; spots, sensor dust, crop/straighten/perspective; local
            adjustments with masks; noise, sharpening, clarity/texture/dehaze;
            save full size; Send to GIMP and back
  Combine   blend two shots (UV + visible, IR + visible), lined up automatically
  Settings  outside programs (Darktable, GIMP, ffmpeg), GIMP plugin, data and logs,
            Run self-test (checks Unveil works on this computer)

Camera profiles (Develop) - any camera, e.g. Nikon D90, Canon EOS R6 Mark II (CR3)
  Lens correction and noise profiles come from darktable's install (lensfun database
  and noiseprofiles.json, found automatically; Settings shows what was found). Newer
  lensfun XML files can go in the data folder's "lensfun" folder (Settings > Open).
  Lens correction: distortion, colour fringing (off by default - visible-light data),
  vignetting; the lens is picked from the photo's EXIF, or choose it.
  Flat field: Make flat field... from shots of an evenly lit target with the same
  lens / filter / focal length / aperture - removes IR hotspots and vignetting.
  Noise reduction measures each photo's own noise (shaped by the camera's profile
  at its ISO), so strength 50 means the same on every camera and ISO.

Highlights and tone equalizer (Develop)
  RAW photos are developed with 2 stops of room above white. Tone curve: Clip (as
  before), Sigmoid (darktable-style roll-off: mid-grey stays, highlights keep detail
  and colour) or Soft highlights. Tone equalizer: brighten / darken by brightness
  zone through an edge-aware mask.

Local adjustments (Develop)
  + Gradient / + Ellipse: drag on the photo; + Range only: by brightness, a channel
  (e.g. blue for an IR sky), hue or saturation. Each has exposure, contrast,
  highlights, shadows, saturation, hue, temperature, tint, clarity, dehaze and
  sharpness. Masks follow crop and perspective. Show mask paints them red.

Spots, dust and crop (Develop)
  Spots and dust: click "Remove spots", then click each spot (Heal, Clone, or Dust
  shadow, which keeps the detail underneath). "Find spots" makes faint dust stand
  out. A dust map (Make dust map..., from 10+ photos of plain sky at f/11 or
  smaller) lets "Remove sensor dust automatically" clean every photo from that
  camera, including in Develop selected. Works with any camera and photo size;
  each camera/size gets its own map.
  Crop and straighten: drag the box; Auto straighten levels horizons; Vertical /
  Horizontal tilt and Auto upright fix converging lines (keystone).
  Saving: TIFF/PNG are 16-bit for GIMP, Photoshop, Krita, Affinity... ;
  "Layers for GIMP / Krita (.ora)" keeps the finished photo, the photo before the
  look, the photo without spot removal and the removed spots as layers.

Videos (AVI, MOV, MP4)
  Clean the video in the Clean tab, then open it in Develop (the cleaned copy is
  used automatically). The Frame slider picks which moment you see; Save video
  as... gives every frame the same look, measured once over the whole clip so the
  colours don't flicker. With ffmpeg: H.264 MP4 with sound; without: no sound.

Your original photos are never changed. Deleting in Review only sends cleaned
copies to the Recycle Bin.
