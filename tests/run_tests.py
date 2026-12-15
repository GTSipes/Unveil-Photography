"""Unveil self-test: checks the engines and Unveil's own logic on made-up test
images in a temporary folder. Your photos, settings and models are never touched
(Unveil's data folder is redirected to the temporary folder while it runs).

    python tests/run_tests.py            (or double-click Run_tests.bat)
    python tests/run_tests.py --raw PHOTO.NEF   also develop one RAW with Darktable (read only)

Writes tests/last_results.txt. Exit code 0 = everything passed.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROG = HERE.parent
sys.path.insert(0, str(PROG))

import numpy as np  # noqa: E402
import cv2  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="unveil_tests_"))
RESULTS = []


def check(name):
    def wrap(fn):
        t0 = time.time()
        try:
            note = fn() or ""
            RESULTS.append(("PASS", name, f"{time.time() - t0:.1f}s {note}".strip()))
        except _Skip as s:
            RESULTS.append(("SKIP", name, str(s)))
        except Exception as e:                       # noqa: BLE001
            RESULTS.append(("FAIL", name, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
        return fn
    return wrap


class _Skip(Exception):
    pass


def scene(w=1200, h=800, seed=0):
    """A detailed test picture: shapes, text and fine texture."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 90, np.uint8)
    for _ in range(60):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (x, y), int(rng.integers(5, 60)), c, -1)
        cv2.line(img, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), c, 2)
    for i in range(0, w, 40):
        cv2.putText(img, "IR", (i, 50 + (i % 7) * 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    img = cv2.add(img, rng.integers(0, 30, img.shape, dtype=np.uint8))
    return img


# ---- redirect Unveil's data folder before anything uses it
import ir_hotpixel_fix as H  # noqa: E402
H.app_data_dir = lambda: TMP / "data"
(TMP / "data").mkdir()
from unveil import core  # noqa: E402
core.data_dir = lambda: TMP / "data"
import ir_color as C  # noqa: E402
import ir_focus as F  # noqa: E402


@check("colour engine: every built-in look renders")
def _():
    img = (scene(400, 260).astype(np.uint16) * 257)
    bad = []
    for p in C.BUILTIN_PRESETS:
        steps = C.build_steps(C.merge_params(p.get("params")), p.get("steps", []))
        out = C.render_full(img, steps, C.measure(steps, C.to_float(img), img.shape[1]))
        if out.shape != img.shape or not np.isfinite(out).all() or out.min() < -0.01 or out.max() > 1.01:
            bad.append(p["name"])
    assert not bad, f"looks with bad output: {bad}"
    return f"{len(C.BUILTIN_PRESETS)} looks"


@check("colour engine: 16-bit TIFF save and reload")
def _():
    img = C.to_float(scene(300, 200).astype(np.uint16) * 257)
    f = TMP / "save.tif"
    C.save_result(f, img)
    back = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
    assert back.dtype == np.uint16 and back.shape == (200, 300, 3)


@check("blur check: blurred copy scores lower, burst finds the softer frame")
def _():
    sharp = cv2.cvtColor(scene(), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    blurry = F.analyse(cv2.GaussianBlur(sharp, (0, 0), 4))
    soft = cv2.GaussianBlur(sharp, (0, 0), 1.6)      # passes on its own, but clearly softer than its burst
    a = F.analyse(sharp)
    assert a["score"] > blurry["score"] + 10, (a["score"], blurry["score"])
    assert F.FocusModel("TEST CAM").base_status(blurry)[0] in F.BASE_FLAGGED
    recs = []
    for i, g in enumerate((sharp, soft, sharp)):
        r = dict(F.analyse(g), src=str(TMP / f"burst_{i}.NEF"), camera="TEST CAM", name=f"burst_{i}.NEF",
                 folder=str(TMP), version=F.VERSION, time=1000.0 + i * 0.5, dhash=F.dhash(g),
                 detail=F.detail_score(g), extras_version=F.EXTRAS_VERSION)
        recs.append(r)
    F.group_bursts(recs, lambda r: F.FocusModel("TEST CAM"))
    assert all(r.get("burst") for r in recs), "not grouped"
    assert recs[1]["burst"]["soft"] and not recs[0]["burst"]["soft"], [r["burst"] for r in recs]
    return f"sharp {a['score']:.0f}, blurred {blurry['score']:.0f}; softer burst frame {recs[1]['burst']['rel']:.0%} of the best"


@check("blur check: Train keeps the current model's knowledge")
def _():
    rng = np.random.default_rng(1)
    base = cv2.cvtColor(scene(800, 540), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    lib = []
    for i in range(80):
        s = float(rng.uniform(0, 5))
        g = cv2.GaussianBlur(base, (0, 0), s) if s > 0.3 else base
        lib.append(dict(F.analyse(g), src=f"/x/{i}.NEF", camera="TEST CAM", version=F.VERSION))
    prior = F.FocusModel("TEST CAM")
    flagged = [r for r in lib if prior.base_status(r)[0] in F.BASE_FLAGGED]
    passed = [r for r in lib if prior.base_status(r)[0] not in F.BASE_FLAGGED]
    assert len(flagged) >= 5 and len(passed) >= 5, (len(flagged), len(passed))
    user = flagged[:8] + passed[:8]
    ys = [1] * len(flagged[:8]) + [0] * len(passed[:8])
    model, rep = F.update_model("TEST CAM", prior, user, ys, lib)
    assert rep["agree_with_old"] > 0.8, rep
    assert set(rep) >= {"new_accuracy", "old_accuracy", "agree_with_old"}
    return f"agrees with current model on {rep['agree_with_old']:.0%}"


@check("blur check: results saved in the background")
def _():
    svc = F.FocusService(TMP / "data")
    f = TMP / "one.jpg"
    cv2.imwrite(str(f), scene(600, 400))
    recs = svc.scan([f])
    assert recs and "score" in recs[0], recs
    svc.decide(recs[0], "keep", "sharp")
    time.sleep(1.6)
    saved = json.loads((TMP / "data" / "focus" / "results.json").read_text())
    assert any(r.get("decision") == "keep" for r in saved.values())
    lab = (TMP / "data" / "focus" / "models" / "labels.jsonl").read_text().splitlines()
    e = json.loads(lab[-1])
    assert e["label"] == "sharp" and "score" in e["analysis"], e


@check("library: ratings and colour labels in Darktable-style sidecars")
def _():
    from unveil import library as LB
    f = TMP / "DSC_0001.NEF"
    f.write_bytes(b"raw")
    LB.write_sidecar(f, rating=4, labels=["red", "green"])
    assert LB.read_sidecar(f) == (4, ["red", "green"])
    g = TMP / "DSC_0002.NEF"
    g.write_bytes(b"raw")
    LB.sidecar(g).write_text('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/'
                             '22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"'
                             ' xmlns:darktable="http://darktable.sf.net/" xmp:Rating="1"><darktable:history><rdf:Seq/>'
                             '</darktable:history></rdf:Description></rdf:RDF></x:xmpmeta>')
    LB.write_sidecar(g, rating=2, labels=["blue"])
    t = LB.sidecar(g).read_text()
    assert LB.read_sidecar(g) == (2, ["blue"]) and "darktable:history" in t


@check("library: RAW+JPEG pairing, filter tags, cleaned copies matched by content")
def _():
    from unveil import library as LB
    d = TMP / "card" / "123NCD90"
    d.mkdir(parents=True)
    for n in ("A.NEF", "A.JPG", "B.JPG"):
        (d / n).write_bytes(n.encode() * 1000)
    pairs = LB.pair_up(LB.list_photos(d))
    assert [(a.name, b.name if b else None) for a, b in pairs] == [("A.NEF", "A.JPG"), ("B.JPG", None)], pairs
    LB.tags().set([d / "A.NEF"], "590")
    assert LB.tags().get(d / "A.JPG") == "590" and LB.raw_wb_for(d / "A.NEF") == "LifePixel Super Color 590nm"
    out = TMP / "out"
    hist = H.History(out / "123NCD90")
    (out / "123NCD90").mkdir(parents=True, exist_ok=True)
    (out / "123NCD90" / "A_clean.tif").write_bytes(b"x")
    hist.record(d / "A.NEF", out / "123NCD90" / "A_clean.tif")
    other = TMP / "card" / "122NCD90"                    # a different photo with the same name
    other.mkdir()
    (other / "A.NEF").write_bytes(b"different" * 500)
    idx = LB.cleaned_index(d, out)
    assert [p.name for p in LB.cleaned_outputs_of(d / "A.NEF", idx)] == ["A_clean.tif"]
    assert LB.cleaned_outputs_of(other / "A.NEF", LB.cleaned_index(other, out)) == []


@check("library: card import skips photos already there (by content)")
def _():
    from unveil import library as LB
    card = TMP / "DCIM" / "100NCD90"
    dest = TMP / "Unprocessed"
    card.mkdir(parents=True)
    (dest / "099NCD90").mkdir(parents=True)
    (card / "DSC_0001.NEF").write_bytes(b"photo one" * 3000)
    (card / "DSC_0002.NEF").write_bytes(b"photo two" * 3000)
    (dest / "099NCD90" / "renamed.NEF").write_bytes(b"photo one" * 3000)
    todo, dup = LB.plan_import([card], dest)
    assert [s.name for s, _ in todo] == ["DSC_0002.NEF"] and [s.name for s, _ in dup] == ["DSC_0001.NEF"]
    done = LB.copy_files(todo)
    assert done[0].read_bytes() == (card / "DSC_0002.NEF").read_bytes()
    assert (card / "DSC_0002.NEF").exists()               # copied, not moved


@check("develop: per-photo settings remembered")
def _():
    from unveil import develop_store as DS
    f = TMP / "DSC_0100.NEF"
    snap = {"params": C.default_params(), "steps": [], "action_label": "", "look": "Original (no changes)",
            "raw_wb": "LifePixel Super Color 590nm", "engine": "Darktable", "highlights": "Inpaint opposed (default)"}
    snap["params"]["exposure"] = 0.7
    DS.put(f, snap)
    back = DS.get(f)
    assert DS.same({k: back[k] for k in snap}, snap) and DS.exists(f) and not DS.exists(TMP / "other.NEF")
    assert "Darktable" in DS.describe(back)


@check("develop selected: batch looks, names, own settings, skipping")
def _():
    from unveil import batch as BT
    from unveil import develop_store as DS
    d = TMP / "batch"
    d.mkdir(exist_ok=True)
    a, b = d / "IMG_0001.JPG", d / "IMG_0002.JPG"
    cv2.imwrite(str(a), cv2.cvtColor(scene(600, 400, 1), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(b), cv2.cvtColor(scene(600, 400, 2), cv2.COLOR_RGB2BGR))
    cur = {"params": C.default_params(), "steps": [], "action_label": "", "look": "Swap test (demo)",
           "raw_wb": "As shot (camera)", "engine": "Unveil (fast)", "highlights": ""}
    cur["params"]["exposure"] = 1.5                   # the open photo's own exposure: not copied by default
    cur["params"]["mixer"] = C.SWAP_RB
    own = dict(cur, look="Own look", params=C.default_params())
    DS.put(b, own)
    entries = [{"path": a, "twin": None, "outputs": [], "tag": ""}, {"path": b, "twin": None, "outputs": [], "tag": ""}]
    out = d / "Color"
    todo, left = BT.plan(entries, cur, BT.OWN_ELSE_CURRENT, out_dir=out, ext=".tif")
    names = sorted(o.name for _, _, o in todo)
    assert names == ["IMG_0001_Swap_test.tif", "IMG_0002_Own_look.tif"], names
    assert next(s for src, s, _ in todo if src == a)["params"]["exposure"] == 0, "exposure was copied"
    done, failed = BT.develop_many(todo)
    assert not failed and len(done) == 2, failed
    img = cv2.imread(str(out / "IMG_0001_Swap_test.tif"), cv2.IMREAD_UNCHANGED)
    assert img is not None and img.dtype == np.uint16 and img.shape[:2] == (400, 600), None if img is None else img.shape
    todo2, left2 = BT.plan(entries, cur, BT.OWN_ELSE_CURRENT, out_dir=out, ext=".tif")
    assert not todo2 and left2["exists"] == 2, left2
    todo3, left3 = BT.plan(entries, cur, BT.OWN_ONLY, out_dir=out, ext=".jpg")
    assert [s for s, _, _ in todo3] == [b] and left3["no_settings"] == 1
    assert a.stat().st_size and DS.get(a) is None           # the originals untouched, nothing remembered for them


@check("videos: a look on every frame, steady colours, sound kept")
def _():
    from unveil import batch as BT
    from unveil import video as V
    d = TMP / "video"
    d.mkdir(exist_ok=True)
    src = d / "DSC_0950.AVI"                   # like the D90's: Motion JPEG AVI, 24 fps
    w, h, n = 640, 360, 48
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 24, (w, h))
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[:] = (40 + 2 * i, 90, 170)           # BGR: getting bluer through the clip
        cv2.rectangle(f, (50 + 8 * i, 100), (150 + 8 * i, 250), (30, 200, 60), -1)
        vw.write(f)
    vw.release()
    meta = V.info(src)
    assert meta["frames"] == n and (meta["width"], meta["height"]) == (w, h), meta
    from unveil import library as LB
    from unveil import review_util as RU
    assert src in LB.list_media(d), "the Library doesn't list videos"
    th = RU.load_rgb(src, 200)
    assert th.shape[1] == 200 and th.dtype == np.uint8, th.shape          # its thumbnail
    p = C.default_params()
    p["mixer"] = C.SWAP_RB
    steps = C.build_steps(p, [{"op": "auto_levels", "enabled": True, "supported": True}])
    ctx = C.measure(steps, V.analysis_strip(src), w)
    a = V.colour_frame(V.read_frame(src, 5), steps, ctx)
    b = V.colour_frame(V.read_frame(src, 5), steps, dict(ctx))
    assert np.array_equal(a, b), "the same frame came out differently"
    notes = []
    for label, use_ff in (("ffmpeg", True), ("no ffmpeg", False)):
        if use_ff and not V.ffmpeg():
            notes.append("ffmpeg not installed - only the silent fallback tested")
            continue
        real = V.ffmpeg
        if not use_ff:
            V.ffmpeg = lambda: None
        try:
            out = d / f"out_{'ff' if use_ff else 'cv'}{V.out_suffix(src, V.ffmpeg())}"
            note = V.export(src, out, steps, ctx)
        finally:
            V.ffmpeg = real
        got = V.info(out)
        assert abs(got["frames"] - n) <= 1 and (got["width"], got["height"]) == (w, h), (label, got)
        o = V.read_frame(out, 20).reshape(-1, 3).mean(0)
        s = V.read_frame(src, 20).reshape(-1, 3).mean(0)
        assert o[2] > o[0] and s[0] > s[2], (label, "red and blue weren't swapped", o, s)   # RGB order
        assert (note == "") == use_ff, (label, note)
    # Batch Develop picks the cleaned copy of a video and saves a video
    clean = d / "DSC_0950_clean.AVI"
    import shutil
    shutil.copyfile(src, clean)
    entry = {"path": src, "twin": None, "outputs": [clean], "tag": ""}
    cur = {"params": p, "steps": [], "look": "Swap test", "raw_wb": "As shot (camera)", "engine": "Unveil (fast)"}
    todo, _ = BT.plan([entry], cur, BT.CURRENT_ALL, out_dir=d / "Color", ext=".tif")
    assert todo[0][0] == clean and todo[0][2].suffix in (".mp4", ".avi"), todo
    done, failed = BT.develop_many(todo)
    assert done and not failed, failed
    return "; ".join(notes) or "with sound via ffmpeg"


@check("develop selected: JPEG quality, smaller size, 2 at a time, NDVI legend, video trim")
def _():
    from unveil import batch as BT
    from unveil import video as V
    d = TMP / "batch2"
    d.mkdir(exist_ok=True)
    entries = []
    for i in range(4):
        f = d / f"IMG_{i:04d}.JPG"
        cv2.imwrite(str(f), cv2.cvtColor(scene(900, 600, 40 + i), cv2.COLOR_RGB2BGR))
        entries.append({"path": f, "twin": None, "outputs": [], "tag": ""})
    ndvi = next(p for p in C.BUILTIN_PRESETS if p["name"].startswith("NDVI"))
    cur = {"params": C.default_params(), "steps": copy.deepcopy(ndvi["steps"]), "look": ndvi["name"],
           "raw_wb": "As shot (camera)", "engine": "Unveil (fast)"}
    out = d / "Color"
    todo, _ = BT.plan(entries, cur, BT.CURRENT_ALL, out_dir=out, ext=".jpg", long_edge=600)
    assert all(o.stem.endswith("_600px") for _, _, o in todo), [o.name for _, _, o in todo]
    order = []
    done, failed = BT.develop_many(todo, workers=2, quality=70, long_edge=600,
                                   progress=lambda i, n, src, err: order.append(i))
    assert not failed and len(done) == 4 and order == [1, 2, 3, 4], (failed, order)
    assert [Path(x).name for x in done] == [o.name for _, _, o in todo], "results out of order"
    img = cv2.imread(str(done[0]))
    assert img.shape[:2] == (400, 600), img.shape
    leg = done[0].with_name(done[0].stem + "_legend.png")
    assert leg.is_file() and cv2.imread(str(leg)).shape[1] == 800, "no NDVI legend"
    big, _ = BT.plan(entries[:1], cur, BT.CURRENT_ALL, out_dir=d / "q95", ext=".jpg", long_edge=600)
    BT.develop_many(big, quality=95, long_edge=600)
    assert big[0][2].stat().st_size > done[0].stat().st_size, "quality setting ignored"
    # a video saved from frame 10 to 29: 20 frames, with the content of those frames
    src = d / "DSC_0951.AVI"
    w, h, n = 320, 240, 48
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 24, (w, h))
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[:] = (5 * i, 5 * i, 5 * i)
        vw.write(f)
    vw.release()
    steps = C.build_steps(C.default_params(), [])
    ctx = C.measure(steps, V.analysis_strip(src), w)
    cut = d / "cut.avi"
    real = V.ffmpeg
    V.ffmpeg = lambda: None
    try:
        V.export(src, cut, steps, ctx, trim=(10, 29))
    finally:
        V.ffmpeg = real
    got = V.info(cut)
    assert abs(got["frames"] - 20) <= 1, got
    first = float(V.read_frame(cut, 0).mean())
    assert abs(first - 50) < 8, first
    return f"4 photos 2 at a time, 600 px JPEGs, legend PNG; video cut to {got['frames']} frames"


@check("darktable: settings file matches Darktable 5.6.2's own layout")
def _():
    from unveil import darktable as DT
    assert DT.exposure_params(0.7).hex() == "00000000000080b93333333f00004842000080c00000000001000000"
    assert DT.highlight_params(5).hex().startswith("05000000") and len(DT.highlight_params(4)) == 48
    x = DT.make_xmp("DSC_0001.dng", 1.0, 4)
    assert 'operation="exposure"' in x and 'operation="highlights"' in x and 'auto_presets_applied="1"' in x


@check("darktable: develop one RAW (optional)")
def _():
    from unveil import darktable as DT
    raw = None
    if "--raw" in sys.argv:
        raw = Path(sys.argv[sys.argv.index("--raw") + 1])
    if raw is None or not raw.is_file():
        raise _Skip("no --raw photo given")
    cli = DT.find_cli()
    if not cli:
        raise _Skip("darktable-cli not found")
    dt = DT.Darktable(cli, TMP / "dt")
    mp = PROG / "hotpixels_D90.npz"
    img, info = dt.develop(raw, mp if mp.is_file() else None, "590", exposure=1.0, max_size=800)
    assert img.dtype == np.uint16 and min(img.shape[:2]) > 300, img.shape
    t0 = time.time()
    dt.develop(raw, mp if mp.is_file() else None, "590", exposure=1.0, max_size=800)
    return f"{DT.version(cli)}, first {info['secs']}s, cached {time.time() - t0:.1f}s"


@check("combine: lines up a shifted and turned frame")
def _():
    from unveil import combine as CB
    a = C.to_float(scene(900, 600, seed=3))
    M = cv2.getRotationMatrix2D((450, 300), 1.2, 1.0)
    M[:, 2] += (14, -9)
    b = cv2.warpAffine(a, M, (900, 600), borderMode=cv2.BORDER_REFLECT)
    W, q = CB.align(a, b)
    assert W is not None and np.abs(W - M).max() < 1.0, (W, M)
    noise = np.random.default_rng(0).random((600, 900, 3)).astype(np.float32)
    W2, _ = CB.align(a, noise)
    assert W2 is None, "matched random noise"
    return f"match {q:.2f}"


@check("GIMP plugin: compiles, never overwrites an earlier edit")
def _():
    src = (PROG / "unveil" / "gimp_plugin_template.txt").read_text(encoding="utf-8")
    src = src.replace("@@INBOX@@", repr(str(TMP / "inbox.jsonl"))).replace(
        "@@HEARTBEAT@@", repr(str(TMP / "hb.json"))).replace("@@LAUNCH@@", "['x']")
    compile(src, "plugin", "exec")
    ns = {}
    exec(src.split("class UnveilSendBack")[0].replace('gi.require_version("Gimp", "3.0")', "")
         .replace("import gi\n", "").replace("from gi.repository import Gimp, GLib, Gio  # noqa: E402\n", ""), ns)
    f = TMP / "P_look.tif"
    f.write_bytes(b"x")
    assert ns["_target"](str(f)).endswith("P_look_gimp.tif")
    (TMP / "P_look_gimp.tif").write_bytes(b"x")
    assert ns["_target"](str(f)).endswith("P_look_gimp_2.tif")
    assert ns["_target"](str(TMP / "P_look_gimp.tif")).endswith("P_look_gimp.tif")


@check("saving: an interrupted save never leaves a broken photo under the real name")
def _():
    f = TMP / "atomic.tif"
    C.save_result(f, C.to_float(scene(200, 120).astype(np.uint16) * 257))
    assert f.is_file() and not (TMP / "atomic.part.tif").exists()


@check("portrait photos: shown upright, boxes and faces line up")
def _():
    from PIL import Image
    img = scene(300, 200)                      # landscape pixels, as the camera stores them
    f = TMP / "portrait.jpg"
    ex = Image.Exif(); ex[0x0112] = 6          # "turn 90 degrees clockwise to view"
    Image.fromarray(img).save(f, exif=ex.tobytes(), quality=95)
    rgb, info = C.load_photo(f)
    assert rgb.shape[0] > rgb.shape[1], f"Develop shows it sideways: {rgb.shape}"
    for o in range(1, 9):                      # a box survives the round trip for every orientation
        b = (0.1, 0.2, 0.4, 0.5)
        back = F.orient_box(F.orient_box(b, o), o, inverse=True)
        assert np.allclose(back[:4], b, atol=1e-6), (o, back)
    assert F.orient_image(img, 6).shape[:2] == (300, 200)


@check("closing: asks first while work is in progress (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    from unveil.app import MainWindow
    w = MainWindow()
    try:
        assert w.busy_tasks() == [], w.busy_tasks()
        w.develop.loading, w.develop._loading_name = True, "DSC_0001.NEF"
        w.library.importing = 12
        tasks = [t for t, _ in w.busy_tasks()]
        assert any("DSC_0001.NEF" in t for t in tasks) and any("12 photos" in t for t in tasks), tasks
        asked = []
        w._ask_close = lambda tk: asked.append(tk) or "keep"
        w.show()
        w.close()
        assert asked and w.isVisible(), "closed without asking"
        w.develop.loading, w.library.importing = False, 0

        def never(tk):
            raise AssertionError("asked when nothing was running")
        w._ask_close = never
        w.close()
        assert not w.isVisible()
    finally:
        w.server.close()
        w.deleteLater()
    return f"listed: {'; '.join(tasks)}"


@check("hot-pixel engine: high-ISO photos also get per-photo detection")
def _():
    from types import SimpleNamespace
    from PIL import Image
    from unveil import cleaner_logic as CL
    d = TMP / "iso"
    d.mkdir(exist_ok=True)

    def jpg(name, iso=None, camera=True):
        ex = Image.Exif()
        if camera:
            ex[271], ex[272] = "NIKON CORPORATION", "NIKON D90"
        if iso:
            ex.get_ifd(0x8769)[34855] = iso
        f = d / name
        Image.fromarray(scene(64, 48)).save(f, exif=ex.tobytes())
        return f
    args = SimpleNamespace(detect_each_iso=1600)
    assert H._each_by_iso(args, jpg("hi.jpg", 3200))
    assert not H._each_by_iso(args, jpg("lo.jpg", 200))
    assert H._each_by_iso(args, jpg("hi_setting.jpg")), "a D90 Hi ISO photo (no ISO in EXIF) should count as high"
    assert not H._each_by_iso(args, jpg("plain.jpg", camera=False)), "a file without camera EXIF isn't high ISO"
    assert not H._each_by_iso(SimpleNamespace(detect_each_iso=0), jpg("hi2.jpg", 3200))
    s = dict(CL.DEFAULTS, input=str(d), output=str(d / "out"))
    assert CL.build_args(s, set_global=False).detect_each_iso == 1600          # on by default
    on_all = CL.build_args(dict(s, detect_each=True), set_global=False)
    assert on_all.detect_each and not on_all.detect_each_iso
    assert CL.build_args(dict(s, detect_each_iso=0), set_global=False).detect_each_iso == 0


def _sky(w, h, seed=0, noise=0.006):
    """A plain, slightly cloudy sky (float RGB): where dust shows best."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.35 + 0.25 * yy / h + 0.05 * np.sin(xx / (w / 6) + seed)
    cl = cv2.resize(cv2.GaussianBlur(rng.random((max(2, h // 16), max(2, w // 16))).astype(np.float32), (0, 0), 3), (w, h))
    img = np.dstack([base * 0.9 + 0.2 * cl, base + 0.2 * cl, base * 1.1 + 0.2 * cl]).astype(np.float32)
    return np.clip(img + rng.normal(0, noise, img.shape).astype(np.float32), 0, 1)


DUST = [(0.2, 0.3, 0.004, 0.06), (0.7, 0.25, 0.006, 0.04), (0.5, 0.65, 0.003, 0.08), (0.85, 0.8, 0.005, 0.05)]


def _dusty(img, o=1):
    """Sensor dust (fixed on the sensor) added to an upright photo shot with EXIF orientation o."""
    import ir_retouch as R
    su = R.unorient(img, o)
    h, w = su.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    att = np.ones((h, w), np.float32)
    for u, v, rf, a in DUST:
        r = rf * max(w, h)
        att *= 1 - a * np.exp(-((xx - u * w) ** 2 + (yy - v * h) ** 2) / (2 * (r * 0.5) ** 2))
    return C.orient(su * att[..., None], o)


@check("retouch: heal, clone and dust lift work at any photo size and shape")
def _():
    import ir_retouch as R
    notes = []
    for w, h in ((640, 480), (801, 1203), (3000, 2000)):
        f = _sky(w, h, 1)
        f8 = (f * 255 + 0.5).astype(np.uint8)
        dirty = f.copy()
        r = max(4, int(0.01 * max(w, h)))
        cx, cy = w // 3, h // 2
        cv2.circle(dirty, (cx, cy), r, (0.02, 0.02, 0.02), -1)
        d16 = (dirty * 65535 + 0.5).astype(np.uint16)
        sx, sy = R.find_source(d16, cx, cy, r * 1.2)
        assert (sx - cx) ** 2 + (sy - cy) ** 2 > (2 * r) ** 2, "source overlaps the spot"
        spot = {"x": cx - w / 2, "y": cy - h / 2, "r": r * 1.2, "sx": sx - w / 2, "sy": sy - h / 2}
        sl = (slice(cy - r, cy + r), slice(cx - r, cx + r))
        for kind in ("heal", "clone"):
            out = C.to_float(R.apply_spots(d16, [dict(spot, kind=kind)], (w, h)))
            err = float(np.abs(out[sl] - f[sl]).mean())
            assert err < 0.03, f"{kind} {w}x{h}: error {err:.3f}"
        # the same spot list on a copy developed a few pixels smaller / half size
        for k in (0.995, 0.5):
            ww, hh = int(w * k), int(h * k)
            small = cv2.resize(d16, (ww, hh), interpolation=cv2.INTER_AREA)
            out = R.apply_spots(small, [dict(spot, kind="heal")], (w, h))
            assert out.shape == small.shape and out.dtype == small.dtype
        # a dust shadow: lifted, detail kept
        dd = _dusty(f)
        dx, dy = DUST[0][0] * w, DUST[0][1] * h
        rr = DUST[0][2] * max(w, h)
        fix = R.apply_spots(dd, [{"x": dx - w / 2, "y": dy - h / 2, "r": rr, "kind": "dust"}], (w, h))
        sl = (slice(int(dy - rr), int(dy + rr) + 1), slice(int(dx - rr), int(dx + rr) + 1))
        e0, e1 = float(np.abs(dd[sl] - f[sl]).mean()), float(np.abs(fix[sl] - f[sl]).mean())
        assert e1 < e0 * 0.6, f"dust lift {w}x{h}: {e0:.4f} -> {e1:.4f}"
        # untouched photo stays identical when there's nothing to do
        assert R.apply_spots(f8, [], None) is f8
        notes.append(f"{w}x{h}")
    return ", ".join(notes)


@check("retouch: dust map from several photos, any orientation, used on others")
def _():
    import ir_retouch as R
    from unveil import dustmap as DM
    w, h = 1800, 1200
    b = R.DustMapBuilder()
    for i in range(6):
        o = 6 if i % 3 == 0 else 1                     # some shot in portrait
        up = C.orient(_sky(w, h, i + 10), o)
        assert b.add(_dusty(up, o), o)
    assert not b.add(_sky(1000, 1000, 3), 1), "a photo of another size was added"
    res = b.result()
    found = [(s["x"] + w / 2, s["y"] + h / 2) for s in res["spots"]]
    hits = sum(any(abs(x - u * w) < 6 and abs(y - v * h) < 6 for x, y in found) for u, v, _, _ in DUST)
    assert hits == len(DUST) and len(found) == len(DUST), f"found {len(found)}, {hits} of {len(DUST)} real"
    m = {"camera": "TEST CAM", "size": res["size"], "photos": res["photos"], "spots": res["spots"], "made": "now"}
    DM.save({"maps": [m]})
    # a new portrait photo (EXIF orientation 8) gets the spots in the right place
    up = C.orient(_sky(w, h, 99), 8)
    dirty = _dusty(up, 8)
    sp = R.dust_spots_for(DM.find_map(*up.shape[1::-1], 8, "TEST CAM"), up.shape[1], up.shape[0], 8)
    fixed = R.apply_spots(dirty, [], None, sp)
    before, after = float(np.abs(dirty - up).mean()), float(np.abs(fixed - up).mean())
    assert after < before * 0.6, f"{before:.5f} -> {after:.5f}"
    # the same photo after it lost its orientation tag (e.g. a cleaned TIFF): found by looking
    sp2 = DM.spots_for(dirty, None, o=1, model="TEST CAM")
    assert len(sp2) == len(sp) and all(abs(a[0] - b2[0]) < 1 and abs(a[1] - b2[1]) < 1 for a, b2 in zip(sp, sp2))
    assert DM.find_map(640, 480, 1, "TEST CAM") is None
    return f"{len(found)} of {len(DUST)} dust spots, {before / max(after, 1e-9):.1f}x less dust"


@check("retouch: straighten, crop and detail steps (strips match the whole photo)")
def _():
    import ir_retouch as R
    img = (np.clip(_sky(1500, 1000, 4) + C.to_float(scene(1500, 1000, 4)) * 0.3, 0, 1) * 65535).astype(np.uint16)
    p = C.default_params()
    p.update(angle=3.0, crop=None, spots_ref=[1500, 1000])
    out = C.prepare(img, p)
    k = R.inscribed_scale(1500, 1000, 3.0)
    assert abs(out.shape[1] - 1500 * k) < 3 and abs(out.shape[0] - 1000 * k) < 3, out.shape
    p.update(angle=0.0, crop=[0.1, 0.2, 0.6, 0.9])
    assert C.prepare(img, p).shape[:2] == (700, 750)
    pt = C.prepare(np.ascontiguousarray(img.transpose(1, 0, 2)), p)
    assert pt.shape[:2] == (1500, 1000), "a crop made on a landscape photo was used on a portrait one"
    for ang in (0, 4.5, -20):
        c = R.auto_crop(1500, 1000, ang)
        assert R.crop_inside(1500, 1000, ang, c)
        assert R.crop_inside(1500, 1000, ang, R.fit_crop(1500, 1000, ang, [0, 0, 1, 1]))
    # auto straighten: a tilted horizon
    hz = np.full((1000, 1500, 3), 0.7, np.float32)
    hz[550:] = 0.3
    M = cv2.getRotationMatrix2D((750, 500), 2.5, 1)
    tilted = cv2.warpAffine(hz, M, (1500, 1000), borderMode=cv2.BORDER_REFLECT)
    a = R.auto_straighten(tilted)
    assert a is not None and abs(a - 2.5) < 0.3, a
    # detail steps: same result in strips (as saving does) and on the whole photo
    q = dict(C.default_params(), nr_lum=50, nr_color=50, sharpen=80, sharpen_mask=30, clarity=50,
             texture=40, dehaze=40, mixer=C.SWAP_RB, auto_levels=True)
    steps = C.build_steps(q)
    an = C.to_float(cv2.resize(img, (900, 600), interpolation=cv2.INTER_AREA))
    ctx = C.measure(steps, an, 1500)
    strips = C.render_full(img, steps, ctx, rows=200)
    whole = C.run_steps(C.to_float(img), steps, dict(ctx, scale=1.0, full_width=1500))
    diff = float(np.abs(strips - whole).max())
    assert diff < 1e-4, f"strips differ by {diff}"
    # neutral detail sliders change nothing
    assert not [s for s in C.build_steps(C.default_params()) if s["op"] in
                ("noise_reduction", "sharpen", "local_contrast", "dehaze")]
    return f"auto straighten {a:+.2f} (true +2.50)"


@check("retouch: layered .ora for GIMP / Krita, cropped saves keep the right size")
def _():
    import zipfile
    import ir_retouch as R
    a = _sky(320, 200, 5)
    m = R.spot_mask(320, 200, [(100, 80, 10)])
    f = TMP / "layers.ora"
    R.save_ora(f, [("Final", a, True), ("Before", a * 0.5, False), ("Spots", m, False)])
    z = zipfile.ZipFile(f)
    assert z.namelist()[0] == "mimetype" and z.read("mimetype") == b"image/openraster"
    assert z.getinfo("mimetype").compress_type == zipfile.ZIP_STORED
    xml = z.read("stack.xml").decode()
    assert xml.count("<layer ") == 3 and 'visibility="hidden"' in xml
    lay = cv2.imdecode(np.frombuffer(z.read("data/layer0.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    assert lay.dtype == np.uint16 and lay.shape == (200, 320, 3)
    msk = cv2.imdecode(np.frombuffer(z.read("data/layer2.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    assert msk.shape == (200, 320, 4) and msk[80, 100, 3] > 60000 and msk[5, 5, 3] == 0
    t = C.save_result(TMP / "crop.tif", a[20:150, 30:300])
    back = cv2.imread(str(t), cv2.IMREAD_UNCHANGED)
    assert back.shape == (130, 270, 3) and back.dtype == np.uint16


@check("develop selected: spots, dust map and crop go along")
def _():
    from unveil import batch as BT
    from unveil import dustmap as DM
    d = TMP / "batch_rt"
    d.mkdir(exist_ok=True)
    src = d / "SKY_0001.png"
    sky = _sky(900, 600, 7)
    cv2.imwrite(str(src), cv2.cvtColor((_dusty(sky) * 65535).astype(np.uint16), cv2.COLOR_RGB2BGR))
    b = __import__("ir_retouch").DustMapBuilder()
    for i in range(4):
        b.add(_dusty(_sky(900, 600, 20 + i)))
    res = b.result()
    DM.save({"maps": [{"camera": "", "size": res["size"], "photos": 4, "spots": res["spots"], "made": "now"}]})
    p = C.default_params()
    p.update(auto_dust=True, crop=[0.0, 0.0, 0.5, 1.0], spots_ref=[900, 600],
             spots=[{"x": -300, "y": 0, "r": 8, "kind": "dust"}])
    s = {"params": p, "steps": [], "look": "Original (no changes)", "raw_wb": "As shot (camera)",
         "engine": "Unveil (fast)", "highlights": ""}
    out = BT.develop_one(src, s, d / "out.tif")
    img = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert img.shape[:2] == (600, 450), img.shape
    got = C.to_float(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    u, v, rf, _ = DUST[0]
    x, y, r = int(u * 900), int(v * 600), int(rf * 900)
    sl = (slice(y - r, y + r), slice(x - r, x + r))
    e0 = float(np.abs(_dusty(sky)[sl] - sky[sl]).mean())
    e1 = float(np.abs(got[sl] - sky[sl]).mean())
    assert e1 < e0 * 0.6, f"dust {e0:.4f} -> {e1:.4f}"
    # another photo with "current settings for all": its own spots and crop aren't copied
    other = BT.settings_for(d / "x.png", None, s, BT.CURRENT_ALL)
    assert other["params"]["crop"] is None and other["params"]["spots"] == [] and other["params"]["auto_dust"]


@check("develop tab: spots, crop, detail, histogram and layered save (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets, QtCore
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import zipfile
    from unveil.app import MainWindow
    from unveil import develop_store as DS

    def wait(cond, secs=30):
        t = time.time()
        while time.time() - t < secs:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return False

    d = TMP / "devtab"
    d.mkdir(exist_ok=True)
    f = d / "PORTRAIT_01.png"
    pic = np.clip(_sky(600, 900, 3) * 0.8 + C.to_float(scene(600, 900, 3)) * 0.2, 0, 1)
    dirty = pic.copy()
    cv2.circle(dirty, (300, 300), 9, (0.0, 0.0, 0.0), -1)
    cv2.imwrite(str(f), cv2.cvtColor((dirty * 65535).astype(np.uint16), cv2.COLOR_RGB2BGR))
    w = MainWindow()
    try:
        dv = w.develop
        dv.load(f)
        assert wait(lambda: not dv.loading and dv.base is not None), "photo didn't open"
        assert dv.src.shape[:2] == (900, 600), dv.src.shape
        dv.size_row.set_value(12)
        dv.toggle_spot_tool(True)
        assert dv.canvas.tool is dv.spot_tool
        tok = dv.prep_token
        dv.add_spot(300, 300)
        assert len(dv.params["spots"]) == 1 and "sx" in dv.params["spots"][0]
        assert wait(lambda: dv.prep_token == tok + 1 and dv.src is not dv.base), "spot not applied"
        fixed = C.to_float(dv.src)
        e0 = float(np.abs(dirty[294:306, 294:306] - pic[294:306, 294:306]).mean())
        e1 = float(np.abs(fixed[294:306, 294:306] - pic[294:306, 294:306]).mean())
        assert e1 < 0.5 * e0 and float(fixed[296:304, 296:304].mean()) > 0.15, (e0, e1)
        dv.undo_spot()
        assert dv.params["spots"] == []
        dv.undo_spot()                                  # nothing left to undo: harmless
        dv.add_spot(300, 300)
        # crop: enter, set a box, leave
        dv.toggle_crop(True)
        assert dv.crop_mode and dv.canvas.tool is dv.crop_tool
        dv.aspect_box.setCurrentText("Free")
        dv._aspect_changed()
        dv.set_crop([0.1, 0.1, 0.9, 0.6], final=True)
        dv.toggle_crop(False)
        assert wait(lambda: dv.src.shape[:2] == (450, 480)), dv.src.shape
        # a spot clicked on the cropped preview lands on the right place of the photo
        bx, by = dv._to_base(10, 10)
        assert abs(bx - 70) < 1 and abs(by - 100) < 1, (bx, by)
        sv = dv.spot_view()[0]
        assert abs(sv[0] - 240) < 1 and abs(sv[1] - 210) < 1, sv
        # straighten keeps the box inside the turned photo
        dv.params["angle"] = 5.0
        dv._angle_changed(False)
        assert __import__("ir_retouch").crop_inside(600, 900, 5.0, dv.params["crop"])
        dv.params["angle"] = 0.0
        dv._angle_changed(False)
        # detail + histogram
        dv.params.update(sharpen=60, nr_lum=30, clarity=20)
        dv.sync_controls()
        dv.request(True)
        assert wait(lambda: dv.hist.hist is not None), "no histogram"
        # remembered with the photo; a look keeps spots, crop and detail
        dv.flush_settings()
        saved = DS.get(f)
        assert saved and saved["params"]["spots"] and saved["params"]["crop"], "edit not remembered"
        dv.apply_preset(C.BUILTIN_PRESETS[1]["name"])
        assert dv.params["spots"] and dv.params["crop"] and dv.params["sharpen"] == 60
        # layered save
        job = dv._save_job()
        out = d / "PORTRAIT_01_layers.ora"
        dv._write(job, out, f)
        z = zipfile.ZipFile(out)
        xml = z.read("stack.xml").decode()
        assert xml.count("<layer ") == 4, xml
        top = cv2.imdecode(np.frombuffer(z.read("data/layer0.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        assert top.shape[:2] == (dv.src.shape[0], dv.src.shape[1]), top.shape
        tif = d / "PORTRAIT_01_flat.tif"
        dv._write(job, tif, f)
        assert cv2.imread(str(tif), cv2.IMREAD_UNCHANGED).shape[:2] == top.shape[:2]
        dv.toggle_spot_tool(False)
        assert dv.canvas.tool is None
    finally:
        w.develop.flush_settings()
        w.server.close()
        w.deleteLater()
        app.processEvents()
    return "spot healed, crop 480x450, 4 layers"


def _tiff_blob(entries, exif=None):
    """A little-endian TIFF with IFD0 entries [(tag, 'ascii'|'short'|'rational', value)] (+ an EXIF IFD)."""
    import struct

    def ifd(ents, start):
        ents = sorted(ents)
        head = struct.pack("<H", len(ents))
        data = b""
        body_start = start + 2 + 12 * len(ents) + 4
        rows = b""
        for tag, typ, val in ents:
            if typ == "ascii":
                raw = val.encode() + b"\0"
                t, cnt = 2, len(raw)
            elif typ == "short":
                raw = struct.pack("<H", val)
                t, cnt = 3, 1
            elif typ == "long":
                raw = struct.pack("<I", val)
                t, cnt = 4, 1
            else:
                vals = val if isinstance(val, (list, tuple)) else [val]
                raw = b"".join(struct.pack("<II", int(round(v * 1000)), 1000) for v in vals)
                t, cnt = 5, len(vals)
            if len(raw) <= 4:
                rows += struct.pack("<HHI", tag, t, cnt) + raw.ljust(4, b"\0")
            else:
                rows += struct.pack("<HHII", tag, t, cnt, body_start + len(data))
                data += raw + (b"\0" if len(raw) % 2 else b"")
        return head + rows + struct.pack("<I", 0) + data
    ents = list(entries)
    first = ifd(ents + ([(0x8769, "long", 0)] if exif else []), 8)
    if exif:
        ex_off = 8 + len(first)
        first = ifd(ents + [(0x8769, "long", ex_off)], 8)
        return b"II*\0" + struct.pack("<I", 8) + first + ifd(exif, ex_off)
    return b"II*\0" + struct.pack("<I", 8) + first


def _box(typ, payload):
    import struct
    return struct.pack(">I", 8 + len(payload)) + typ.encode() + payload


@check("camera data: CR3 (Canon EOS R6 Mark II), NEF-style TIFF and JPEG EXIF")
def _():
    import ir_meta as M
    cmt1 = _tiff_blob([(0x010F, "ascii", "Canon"), (0x0110, "ascii", "Canon EOS R6m2"), (0x0112, "short", 6)])
    cmt2 = _tiff_blob([(0x829D, "rational", 8.0), (0x8827, "short", 6400), (0x920A, "rational", 35.0),
                       (0xA434, "ascii", "RF24-105mm F4 L IS USM")])
    canon_uuid = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")
    moov = _box("moov", _box("uuid", canon_uuid + _box("CMT1", cmt1) + _box("CMT2", cmt2)))
    f = TMP / "IMG_0001.CR3"
    f.write_bytes(_box("ftyp", b"crx \0\0\0\1crx isom") + moov + _box("mdat", b"\0" * 64))
    m = M.read(f)
    assert m["camera"] == "Canon EOS R6m2" and m["iso"] == 6400 and abs(m["fnumber"] - 8) < 1e-6, m
    assert m["focal"] == 35 and m["lens"] == "RF24-105mm F4 L IS USM" and m["orientation"] == 6, m
    t = TMP / "nef_like.tif"
    t.write_bytes(_tiff_blob([(0x010F, "ascii", "NIKON CORPORATION"), (0x0110, "ascii", "NIKON D90")],
                             exif=[(0x8827, "short", 3200), (0x829D, "rational", 14.0), (0x920A, "rational", 130.0)]))
    m2 = M.read(t)
    assert m2["camera"] == "NIKON D90" and m2["iso"] == 3200 and m2["focal"] == 130, m2
    from PIL import Image
    ex = Image.Exif()
    ex[271], ex[272] = "Canon", "Canon EOS R6m2"
    ex.get_ifd(0x8769)[34855] = 400
    j = TMP / "r6.jpg"
    Image.fromarray(scene(64, 48)).save(j, exif=ex.tobytes())
    m3 = M.read(j)
    assert m3["camera"] == "Canon EOS R6m2" and m3["iso"] == 400, m3


LENSFUN_XML = """<lensdatabase version="1">
  <mount><name>Canon RF</name><compat>Canon EF</compat></mount>
  <camera><maker>Canon</maker><model>Canon EOS R6m2</model><model lang="en">EOS R6 Mark II</model>
    <mount>Canon RF</mount><cropfactor>1</cropfactor></camera>
  <camera><maker>Nikon Corporation</maker><model>Nikon D90</model><mount>Nikon F AF</mount><cropfactor>1.523</cropfactor></camera>
  <lens><maker>Canon</maker><model>Canon RF 24-105mm F4L IS USM</model><mount>Canon RF</mount><cropfactor>1.0</cropfactor>
    <calibration>
      <distortion model="ptlens" focal="24.0" a="0.024775" b="-0.084337" c="0.064191"/>
      <distortion model="ptlens" focal="105.0" a="0.013584" b="-0.046043" c="0.069072"/>
      <tca model="poly3" focal="24.0" vr="1.0002511" vb="1.0000958"/>
      <vignetting model="pa" focal="24" aperture="4" distance="1000" k1="-0.5432" k2="-0.6651" k3="0.4241"/>
      <vignetting model="pa" focal="24" aperture="8" distance="1000" k1="-0.7077" k2="0.1" k3="0.0"/>
    </calibration></lens>
  <lens><maker>Canon</maker><model>Canon EF 24-105mm f/4L IS USM</model><mount>Canon EF</mount><cropfactor>1.0</cropfactor>
    <calibration><distortion model="poly3" focal="24" k1="-0.02"/></calibration></lens>
  <lens><maker>Nikon</maker><model>Nikon AF-S DX VR Zoom-Nikkor 18-200mm f/3.5-5.6G IF-ED</model><mount>Nikon F AF</mount>
    <cropfactor>1.5</cropfactor><calibration><distortion model="ptlens" focal="18" a="0.03144" b="-0.10111" c="0.07201"/>
    </calibration></lens>
</lensdatabase>"""


@check("lens correction: lensfun profiles for the R6 Mark II and D90, distortion fixed")
def _():
    import ir_lens as L
    d = TMP / "lensfun"
    d.mkdir(exist_ok=True)
    (d / "test.xml").write_text(LENSFUN_XML, encoding="utf-8")
    db = L.LensDB([d])
    r6 = db.find_camera("Canon", "Canon EOS R6m2")
    assert r6 and r6["crop"] == 1.0
    best = db.find_lenses({"lens": "RF24-105mm F4 L IS USM"}, r6)
    assert best and best[0]["model"] == "Canon RF 24-105mm F4L IS USM", [b["model"] for b in best]
    assert db.find_lenses({"lens": "EF24-105mm f/4L IS USM"}, r6)[0]["model"].startswith("Canon EF"), "adapted EF lens"
    d90 = db.find_camera("NIKON CORPORATION", "NIKON D90")
    nk = db.find_lenses({"lens_range": (18.0, 200.0, 3.5, 5.6)}, d90)
    assert nk and "18-200" in nk[0]["model"]
    corr = L.Correction(best[0], 1.0, focal=24, fnumber=5.6, autoscale=False)
    assert corr.dist["model"] == "ptlens" and corr.vig and -0.71 < corr.vig[0] < -0.54   # between f/4 and f/8
    # a grid, distorted the way this lens distorts it, comes back straight
    w, h = 900, 600
    G = np.full((h, w), 0.8, np.float32)
    G[:, ::60] = 0.1
    G[::60, :] = 0.1
    G = cv2.GaussianBlur(G, (0, 0), 1.0)
    ud, _ = corr._units(w, h)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    ru = np.linspace(0, 3, 20000)
    rd = corr._rd(ru)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = np.hypot(xx - cx, yy - cy) * ud
    f = np.where(r > 0, np.interp(r, rd, ru) / np.maximum(r, 1e-12), 1)
    D = cv2.remap(G, (cx + (xx - cx) * f).astype(np.float32), (cy + (yy - cy) * f).astype(np.float32), cv2.INTER_LINEAR)
    (mx, my), = corr.maps(w, h)
    fixed = cv2.remap(D, mx, my, cv2.INTER_LINEAR)
    e0, e1 = float(np.abs(D - G)[30:-30, 30:-30].mean()), float(np.abs(fixed - G)[30:-30, 30:-30].mean())
    assert e1 < e0 * 0.35, (e0, e1)
    g = corr.vignetting_gain(w, h)
    assert abs(g[h // 2, w // 2] - 1) < 0.02 and g[0, 0] > 1.5
    out = corr.apply((np.random.rand(301, 451, 3) * 65535).astype(np.uint16))
    assert out.shape == (301, 451, 3) and out.dtype == np.uint16
    # flat field: a hotspot divided out
    yy, xx = np.mgrid[0:300, 0:450].astype(np.float32)
    hot = 1 + 0.5 * np.exp(-((xx - 225) ** 2 + (yy - 150) ** 2) / (2 * 60 ** 2))
    flat_shot = C.to_gamma(np.clip(np.dstack([0.3 * hot] * 3), 0, 1))
    fm = L.flat_from([(flat_shot * 65535).astype(np.uint16)])
    photo = C.to_gamma(np.clip(np.dstack([0.25 * hot] * 3), 0, 1)).astype(np.float32)
    fl = C.to_linear(L.apply_flat(photo, fm))
    assert fl[..., 1].std() / fl[..., 1].mean() < 0.03, fl[..., 1].std() / fl[..., 1].mean()
    return f"distortion error {e0:.3f} -> {e1:.3f}"


@check("noise: measured per photo, camera profile by ISO, noise reduction keeps detail")
def _():
    import ir_noise as N
    import ir_retouch as R
    rng = np.random.default_rng(4)
    h, w = 900, 1300
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lin = np.dstack([0.02 + 0.9 * (xx / w) * (0.3 + 0.7 * yy / h)] * 3) * np.array([0.8, 1, 0.6], np.float32)
    A = np.array([4e-4, 2e-4, 6e-4])
    B = np.array([2e-6, 1e-6, 3e-6])
    noisy = C.to_gamma(np.clip(lin + rng.normal(0, 1, lin.shape) * np.sqrt(A * lin + B), 0, 1)).astype(np.float32)
    m = N.fit(N.measure(noisy))
    for c in range(3):
        assert abs(m["A"][c] / A[c] - 1) < 0.2, (m["A"], A)
    prof = {"noiseprofiles": [{"maker": "Canon", "models": [{"model": "EOS R6 Mark II", "profiles": [
        {"iso": 100, "a": [1e-6, 1e-6, 1e-6], "b": [1e-9, 1e-9, 1e-9]},
        {"iso": 6400, "a": [6e-5, 3e-5, 5e-5], "b": [2e-7, 2e-7, 2e-7]}]}]}]}
    pf = TMP / "noiseprofiles.json"
    pf.write_text(json.dumps(prof), encoding="utf-8")
    P = N.load_profiles(pf)
    a, b = N.profile_for(P, "Canon", "Canon EOS R6m2", 800)
    assert 1e-6 < a[0] < 6e-5, a
    mixed = N.fit(N.measure(noisy), (a, b))
    assert mixed and mixed["A"][1] > 0
    # on a clean, detailed photo noise reduction set high must not wash detail away
    clean = cv2.GaussianBlur(C.to_float(scene(800, 600, 7)), (0, 0), 1.0)      # detail, no grain
    cl = R.op_noise_reduction(clean, 80, 0, 1.0, N.fit(N.measure(clean)))
    assert float(np.abs(cl - clean).mean()) < 0.01, float(np.abs(cl - clean).mean())
    return f"A fitted {[round(x / y, 2) for x, y in zip(m['A'], A)]} of the truth"


@check("tone: RAW headroom unchanged with 'clip', sigmoid keeps mid-grey, tone equalizer in strips")
def _():
    import ir_tone as T
    base = C.to_float(scene(600, 400, 8))
    dark = (C.to_gamma(C.to_linear(base) / 4) * 65535).astype(np.uint16)     # like a RAW developed with headroom
    p = dict(C.default_params(), mixer=C.SWAP_RB)
    a = C.run_steps(base, C.build_steps(p), {"scale": 1.0, "full_width": 600})
    b = C.run_steps(C.to_float(dark), C.build_steps(p, [], 4.0), {"scale": 1.0, "full_width": 600})
    assert float(np.abs(a - b).mean()) < 0.003, float(np.abs(a - b).mean())
    prm = T.sigmoid_params(1.0, 4.0)
    assert abs(T._sigmoid(np.float32(0.18), prm) - 0.18) < 1e-3 and abs(T._sigmoid(np.float32(4.0), prm) - 1) < 1e-3
    q = dict(p, tone_curve="sigmoid", teq=[0, 0, 0.8, 0.3, 0, -0.5, -0.5], teq_smooth=60)
    steps = C.build_steps(q, [], 4.0)
    an = cv2.resize(C.to_float(dark), (300, 200), interpolation=cv2.INTER_AREA)
    ctx = C.measure(steps, an, 600)
    whole = C.run_steps(C.to_float(dark), steps, dict(ctx, scale=1.0, full_width=600))
    strips = C.render_full(dark, steps, ctx, rows=90)
    assert float(np.abs(whole - strips).max()) < 1e-4
    assert whole.max() <= 1.0 and whole.min() >= 0.0


@check("masks: local adjustments where drawn, follow a crop, same in strips")
def _():
    img = (C.to_float(scene(800, 600, 9)) * 0.6 + 0.2).astype(np.float32)
    u16 = (img * 65535).astype(np.uint16)
    adj = {"name": "e", "on": True, "shapes": [{"type": "ellipse", "x": -200, "y": 0, "rx": 80, "ry": 80,
                                                 "angle": 0, "feather": 0.2}], "exposure": 1.0}
    grad = {"name": "g", "on": True, "shapes": [{"type": "gradient", "x1": 0, "y1": -300, "x2": 0, "y2": 0}],
            "saturation": -100}
    p = dict(C.default_params(), local=[adj, grad], spots_ref=[800, 600])
    steps = C.build_steps(p)
    ctx = C.measure(steps, cv2.resize(img, (400, 300)), 800)
    ctx.update(C.mask_context(p, 800, 600))
    out = C.render_full(u16, steps, ctx, rows=70)
    assert out[300, 200].mean() > img[300, 200].mean() + 0.1, "ellipse brightened its centre"
    assert abs(out[300, 600].mean() - C.to_float(u16)[300, 600].mean()) < 0.01, "outside untouched"
    top = out[20, 400]
    assert top.max() - top.min() < 0.02, "gradient took colour out at the top"
    whole = C.run_steps(C.to_float(u16), steps, dict(ctx, scale=1.0, full_width=800, origin=(0, 0)))
    assert float(np.abs(whole - out).max()) < 1e-4
    # cropped: the ellipse stays on the same part of the photo
    pc = dict(p, crop=[0.0, 0.25, 0.5, 0.75])
    work = C.prepare(u16, pc)
    ctx2 = C.measure(C.build_steps(pc), cv2.resize(C.to_float(work), (200, 150)), work.shape[1])
    ctx2.update(C.mask_context(pc, 800, 600))
    out2 = C.render_full(work, C.build_steps(pc), ctx2)
    assert out2.shape[:2] == (300, 400)
    assert abs(out2[150, 200].mean() - out[300, 200].mean()) < 0.01


@check("perspective: auto upright finds a tilted building, crop stays inside")
def _():
    import ir_retouch as R
    h, w = 1000, 1500
    img = np.full((h, w, 3), 0.6, np.float32)
    img[700:] = 0.35
    for x in range(150, 1400, 150):
        cv2.rectangle(img, (x, 150), (x + 30, 900), (0.1, 0.1, 0.1), -1)
    M = R._frame_matrix(w, h, 0, (7.0, 0, 28))
    tilted = cv2.warpPerspective(img, np.linalg.inv(M), (w, h), borderMode=cv2.BORDER_REPLICATE)
    a, pv, ph = R.auto_perspective(tilted, "vertical", 28)
    assert abs(pv - 7.0) < 1.0 and abs(a) < 0.5, (a, pv, ph)
    c = R.auto_crop(w, h, a, None, (pv, ph, 28))
    assert R.crop_inside(w, h, a, c, persp=(pv, ph, 28))
    out = R.apply_geometry(tilted, a, None, (pv, ph, 28))
    assert out.shape[0] > 0.7 * h
    return f"tilt {pv:+.1f} (true +7.0)"


@check("develop tab: tone, lens, perspective and masks controls (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil.app import MainWindow

    def wait(cond, secs=30):
        t = time.time()
        while time.time() - t < secs:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return False
    d = TMP / "devtab2"
    d.mkdir(exist_ok=True)
    f = d / "LAND_01.png"
    cv2.imwrite(str(f), cv2.cvtColor((C.to_float(scene(900, 600, 11)) * 65535).astype(np.uint16), cv2.COLOR_RGB2BGR))
    w = MainWindow()
    try:
        dv = w.develop
        dv.load(f)
        assert wait(lambda: not dv.loading and dv.base is not None)
        dv.tone_box.setCurrentText("Sigmoid (darktable-style)")
        dv._tone_changed()
        assert dv.params["tone_curve"] == "sigmoid"
        dv.add_adjustment("gradient")
        assert dv.canvas.tool is dv.mask_tool and dv.mask_tool.adding == "gradient"
        dv.shape_added({"type": "gradient", "x1": 450, "y1": 0, "x2": 450, "y2": 300})
        dv._adj_slider("exposure", -1.0, False)
        a = dv.params["local"][0]
        assert a["shapes"][0]["type"] == "gradient" and a["exposure"] == -1.0
        v = dv.shape_to_view(a["shapes"][0])
        assert abs(v["x1"] - 450) < 1 and abs(v["y2"] - 300) < 1, v
        dv.params["persp_v"] = 4.0
        dv._angle_changed(False)
        assert wait(lambda: dv.src.shape[:2] != (600, 900)), "perspective not applied"
        v2 = dv.shape_to_view(a["shapes"][0])            # the shape moves with the photo
        assert abs(v2["y2"] - v["y2"]) > 1
        dv.lens_chk.setChecked(True)                      # no lens data for a PNG: must not break
        assert wait(lambda: "lens" in dv.lens_lbl.text().lower() or "not" in dv.lens_lbl.text().lower(), 10)
        dv.show_mask_chk.setChecked(True)
        dv.request(True)
        assert wait(lambda: dv.hist.hist is not None)
        job = dv._save_job()
        out = d / "LAND_01_t.tif"
        dv._write(job, out, f)
        assert cv2.imread(str(out), cv2.IMREAD_UNCHANGED).shape[:2] == dv.src.shape[:2]
        dv.delete_adjustment()
        assert dv.params["local"] == []
    finally:
        w.develop.flush_settings()
        w.server.close()
        w.deleteLater()
        app.processEvents()


@check("tone: white point follows the photo's headroom (JPEG white stays white, RAW highlights fit)")
def _():
    import ir_tone as T
    for hr in (1.0, 4.0):
        p = dict(C.default_params(), tone_curve="sigmoid")
        st = [s for s in C.build_steps(p, [], hr) if s["op"] == "scene"][0]
        assert abs(st["white"] - hr) < 1e-6, st["white"]
        lin = np.array([[[hr, hr, hr], [hr * 0.75] * 3, [0.18] * 3]], np.float32)
        out = T.tone_curve(lin, "sigmoid", 1.0, st["white"], 100)
        assert out[0, 0, 0] > 0.985, f"headroom {hr}: brightest value shown at {out[0, 0, 0]:.3f}"
        assert out[0, 1, 0] < out[0, 0, 0] - 0.01, "highlights below white still distinct"
        assert abs(out[0, 2, 0] - 0.18) < 0.01
        soft = T.tone_curve(lin, "soft", 1.0, st["white"], 100)
        assert soft[0, 0, 0] > 0.985 and abs(soft[0, 2, 0] - 0.18) < 1e-4


@check("measure: runs only up to the last automatic step, same values")
def _():
    img = C.to_float(scene(400, 300, 12))
    p = dict(C.default_params(), mixer=C.SWAP_RB, auto_levels=True, sharpen=60, glow=30)
    steps = C.build_steps(p)
    a = C.measure(steps, img, 400)
    s = a["stats"]
    assert list(s) == [i for i, st in enumerate(steps) if st["op"] == "auto_levels"]
    full = dict(C.measure([*steps], img, 400))
    assert np.allclose(full["stats"][list(s)[0]][0], s[list(s)[0]][0])


@check("develop tab: looks keep or bring detail, reset crop, lens-corrected tools, mask preview (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil.app import MainWindow
    from unveil import develop_tab as DTB

    def wait(cond, secs=30):
        t = time.time()
        while time.time() - t < secs:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return False
    d = TMP / "devtab3"
    d.mkdir(exist_ok=True)
    f = d / "LOOKS_01.png"
    img = np.clip(C.to_float(scene(800, 500, 13)) * 0.5, 0, 1)
    cv2.imwrite(str(f), cv2.cvtColor((img * 65535).astype(np.uint16), cv2.COLOR_RGB2BGR))
    w = MainWindow()
    try:
        dv = w.develop
        dv.load(f)
        assert wait(lambda: not dv.loading and dv.base is not None)
        # 1. a built-in look keeps the photo's detail settings
        dv.params.update(nr_lum=40, clarity=25, lens_on=True)
        dv.apply_preset(C.BUILTIN_PRESETS[1]["name"])
        assert dv.params["nr_lum"] == 40 and dv.params["clarity"] == 25 and dv.params["lens_on"]
        # 2. a saved look brings its own (and leaves camera / lens settings alone)
        dv.params.update(tone_curve="sigmoid", clarity=60, nr_lum=10)
        look = {k: v for k, v in dv.params.items() if k not in DTB.RETOUCH + DTB.CAMERA}
        lp = dv._user_dir() / "TestLook.json"
        C.save_look(lp, "TestLook", look, [], about="test")
        dv._fill_presets()
        dv.params.update(tone_curve="clip", clarity=0, nr_lum=0, lens_on=False)
        dv.apply_preset("My look: TestLook")
        assert dv.params["tone_curve"] == "sigmoid" and dv.params["clarity"] == 60 and dv.params["nr_lum"] == 10
        assert dv.params["lens_on"] is False, "a look must not switch lens correction"
        assert "lens_on" not in json.loads(lp.read_text(encoding="utf-8")).get("params", {})
        # 3. reset crop clears the tilt
        dv.params.update(persp_v=5.0, persp_h=-3.0, angle=2.0)
        dv.reset_crop()
        assert dv.params["persp_v"] == 0 and dv.params["persp_h"] == 0 and dv.params["angle"] == 0
        # 4. the auto tools and the heal search use the lens-corrected photo
        assert dv._lc() is not None and dv._lc().shape == dv.base.shape
        shifted = np.roll(dv.base, 7, axis=1)
        dv.base_lc = shifted
        assert dv._lc() is shifted
        dv.base_lc = dv.base
        # 5. the mask preview is worked out on the finished colours, not the original
        dv.params.update(lens_on=False, tone_curve="clip", clarity=0, nr_lum=0, exposure=2.0)
        dv.add_adjustment(None)                             # range only: brightness 60..100 %
        dv.canvas.set_tool(None)
        dv.show_mask_chk.setChecked(True)
        assert wait(lambda: dv.src is not None)
        z, ox, oy, cw, ch = dv.canvas.view()
        r = {"params": dv._eff_params(copy.deepcopy(dv.params)), "steps": [], "clip": False, "zoom": z,
             "ox": ox, "oy": oy, "cw": cw, "ch": ch, "quick": False, "original": False, "src": dv.src,
             "ver": dv.src_ver, "split": False, "outclip": False, "visualize": False, "an": dv.analysis,
             "headroom": dv.headroom, "nlf": None, "maskctx": dv._mask_ctx(), "mask_show": dv._mask_shown(),
             "mask_index": 0}
        rgb, _, _ = dv._render(r)
        red = (rgb[..., 0].astype(int) - rgb[..., 1] > 60).mean()
        src_bright = (C.to_float(dv.src).mean(2) > 0.6).mean()
        assert red > src_bright + 0.2, f"preview red {red:.2f}, bright before the look {src_bright:.2f}"
    finally:
        w.develop.flush_settings()
        w.server.close()
        w.deleteLater()
        app.processEvents()


@check("speed: export bands match the whole photo exactly, fast filters stay close to exact")
def _():
    import ir_retouch as RT
    src = scene(1500, 1000, 21)
    p = dict(C.default_params(), nr_lum=40, nr_color=40, sharpen=50, clarity=30, texture=20, dehaze=25,
             tone_curve="sigmoid", teq=[0.5, 0.3, 0, 0, -0.3, -0.5, 0])
    p["local"] = [dict(shapes=[dict(kind="ellipse", cx=0, cy=0, rx=300, ry=200)], exposure=0.5, clarity=20, on=True)]
    steps = C.build_steps(p, [], 1.0)
    ctx = C.measure(steps, cv2.resize(C.to_float(src), (900, 600), interpolation=cv2.INTER_AREA), 1500,
                    C.mask_context(p, 1500, 1000))
    whole = C.run_steps(C.to_float(src), steps, dict(ctx, scale=1.0, full_width=1500, origin=(0, 0)))
    for rows, wk in ((130, 1), (97, 3), (1000, 2)):          # small bands, odd sizes, in parallel
        out = C.render_full(src, steps, ctx, rows=rows, workers=wk)
        assert np.abs(out - whole).max() == 0, f"bands of {rows} rows differ"
    y = RT.luma(C.to_float(src)).astype(np.float32)
    for r, eps in ((40, 0.008), (120, 1e-3)):                # hard-edged test picture: the worst case
        ex = RT.guided_filter(y, y, r, eps, exact=True)
        fa = RT.guided_filter(y, y, r, eps)
        d = np.abs(ex - fa)
        assert RT.guided_step(r) > 1 and d.mean() < 0.003 and d.max() < 0.07, f"r {r}: {d.mean():.4f} {d.max():.3f}"
    # spots: only their windows are worked on, same result as working on the whole photo in floating point
    f = C.to_float(src)
    spots = [dict(x=-200, y=-100, r=25, kind="heal", sx=-120, sy=-100), dict(x=740, y=490, r=30, kind="clone",
             sx=600, sy=400), dict(x=0, y=0, r=20, kind="dust")]
    a = RT.apply_spots(f, spots, (1500, 1000), [(100.0, 100.0, 8.0, 0.1)])
    assert a is not f and np.abs(a - f).max() > 0.01 and np.array_equal(f, C.to_float(src))
    b = RT.apply_spots((f * 65535 + 0.5).astype(np.uint16), spots, (1500, 1000), [(100.0, 100.0, 8.0, 0.1)])
    assert b.dtype == np.uint16 and np.abs(C.to_float(b) - a).mean() < 1e-4


@check("develop tab: spots and crop reuse the lens-corrected photo and noise model, newest change only (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil.app import MainWindow
    from unveil import develop_tab as DTB

    def wait(cond, secs=30):
        t = time.time()
        while time.time() - t < secs:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return False
    d = TMP / "devtab4"
    d.mkdir(exist_ok=True)
    f = d / "PREP_01.png"
    cv2.imwrite(str(f), cv2.cvtColor(scene(900, 600, 17), cv2.COLOR_RGB2BGR))
    w = MainWindow()
    calls = {"noise": 0, "prepare": 0}
    real_noise, real_prepare = DTB.LN.noise_model, DTB.C.prepare

    def noise(*a, **k):
        calls["noise"] += 1
        return real_noise(*a, **k)

    def prepare(*a, **k):
        calls["prepare"] += 1
        return real_prepare(*a, **k)
    try:
        dv = w.develop
        dv.load(f)
        assert wait(lambda: not dv.loading and dv.base is not None)
        DTB.LN.noise_model, DTB.C.prepare = noise, prepare
        lc = dv.base_lc
        ver = dv.src_ver
        dv.params["spots"] = [dict(x=10, y=10, r=12, kind="heal", sx=60, sy=10)]
        dv.params["spots_ref"] = [900, 600]
        dv._reprep()
        assert wait(lambda: dv.src_ver > ver)
        assert calls["noise"] == 0 and dv.base_lc is lc, "a spot must not redo the lens stage or the noise model"
        # several quick changes: only the newest is worked out to the end
        ver = dv.src_ver
        calls["prepare"] = 0
        for a in (0.5, 1.0, 1.5, 2.0, 2.5):
            dv.params["angle"] = a
            dv._reprep()
        assert wait(lambda: dv.src_ver > ver and not dv._prep_busy)
        assert calls["prepare"] <= 2, f"{calls['prepare']} prepares for 5 quick changes"
        assert dv.src.shape[:2] != (600, 900) or dv.params["angle"] == 2.5
        # a camera setting does redo it
        ver = dv.src_ver
        dv.params["auto_dust"] = not dv.params.get("auto_dust")
        dv._reprep()
        assert wait(lambda: dv.src_ver > ver)
        assert calls["noise"] == 1
    finally:
        DTB.LN.noise_model, DTB.C.prepare = real_noise, real_prepare
        w.develop.flush_settings()
        w.server.close()
        w.deleteLater()
        app.processEvents()


@check("aerochrome by white balance: foliage to crimson, sky to cyan, clouds white, works without sky")
def _():
    import copy as _copy
    rng = np.random.default_rng(5)
    lin = np.zeros((300, 400, 3), np.float32)
    lin[:120] = np.array([0.55, 0.32, 0.27]) * 0.6           # 590nm sky: visible red (peach)
    lin[120:] = np.array([0.20, 0.36, 0.53]) * 0.9           # foliage: infrared-bright (light cyan)
    lin[20:60, 40:160] = 0.85                                # a white cloud
    lin *= rng.uniform(0.85, 1.15, (300, 400, 1)).astype(np.float32)
    img = C.to_gamma(np.clip(lin, 0, 1))
    pr = next(p for p in C.BUILTIN_PRESETS if p["name"].startswith("Aerochrome by white balance, crimson"))
    p = C.merge_params(_copy.deepcopy(pr["params"]))
    steps = C.build_steps(p, _copy.deepcopy(pr["steps"]))
    ctx = C.measure(steps, img, 400)
    out = C.run_steps(img, steps, dict(ctx, scale=1.0, full_width=400, origin=(0, 0)))
    fol, sky, cloud = out[150:, :].reshape(-1, 3).mean(0), out[80:115, 250:].reshape(-1, 3).mean(0), \
        out[30:50, 60:140].reshape(-1, 3).mean(0)
    assert fol[0] > fol[1] + 0.25 and fol[0] > fol[2] + 0.1, f"foliage {fol}"
    assert sky[2] > sky[0] + 0.1 and sky[1] > sky[0] + 0.05, f"sky {sky}"
    assert cloud.min() > 0.75 and cloud.max() - cloud.min() < 0.08, f"cloud {cloud}"
    st = list(ctx["stats"].values())[0]
    assert st["foliage_found"] > 0.9 and st["sky_found"] > 0.9
    # foliage only: the filter's usual sky colour stands in, colours stay sensible
    ctx2 = C.measure(steps, img[150:], 400)
    out2 = C.run_steps(img[150:], steps, dict(ctx2, scale=1.0, full_width=400, origin=(0, 0)))
    st2 = list(ctx2["stats"].values())[0]
    f2 = out2.reshape(-1, 3).mean(0)
    assert st2["sky_found"] < 0.1 and f2[0] > f2[1] + 0.2 and np.abs(np.asarray(st2["M"])).max() < 12
    # export in bands matches the whole photo
    u = (img * 65535 + 0.5).astype(np.uint16)
    full = C.render_full(u, steps, ctx, rows=70, workers=2)
    whole = C.run_steps(C.to_float(u), steps, dict(ctx, scale=1.0, full_width=400, origin=(0, 0)))
    assert np.abs(full - whole).max() == 0


@check("night sky: stars matched across turned frames, stack removes a satellite trail and noise")
def _():
    import ir_astro as AS
    ref = AS.synthetic_sky(900, 600, seed=4)
    rs = AS.find_stars(ref)
    assert len(rs) > 60
    mov = AS.synthetic_sky(900, 600, seed=4, shift=(37, -21), turn=2.0)
    M, n = AS.match_stars(rs, AS.find_stars(mov))
    assert M is not None and n > 40, n
    # the sky point under reference pixel p shows at mov pixel q; M must take q back to p
    a = np.radians(2.0)
    p = np.array([500.0, 260.0])
    W, H = 900 * 1.6, 600 * 1.6
    sky = p - [450, 300] + [W / 2, H / 2]
    q = np.array([np.cos(a) * (sky[0] - W / 2 - 37) + np.sin(a) * (sky[1] - H / 2 + 21) + 450,
                  -np.sin(a) * (sky[0] - W / 2 - 37) + np.cos(a) * (sky[1] - H / 2 + 21) + 300])
    back = M[:, :2] @ q + M[:, 2]
    assert np.abs(back - p).max() < 0.5, (back, p)
    frames = {f"f{i}": AS.synthetic_sky(900, 600, seed=4, shift=(i * 3.0, -i * 2.0), turn=i * 0.2, trail=(i == 3))
              for i in range(7)}
    clean = dict(frames)
    clean["f3"] = AS.synthetic_sky(900, 600, seed=4, shift=(9.0, -6.0), turn=0.6)
    out, notes = AS.stack(list(frames), lambda k: C.to_gamma(frames[k]))
    ref_out, _ = AS.stack(list(clean), lambda k: C.to_gamma(clean[k]))
    assert notes[0].startswith("Stacked 7 of 7"), notes[0]
    assert np.abs(C.to_linear(out) - C.to_linear(ref_out)).max() < 0.012, "trail not rejected"
    hp = lambda x: float(np.std(x[480:580, 40:240, 1] - cv2.GaussianBlur(x[480:580, 40:240, 1], (0, 0), 3)))
    one, st = frames["f0"], C.to_linear(out)
    assert hp(one) / hp(st) > 2.0, f"noise only {hp(one) / hp(st):.2f}x lower"
    return f"turn fit within 0.5 px, noise {hp(one) / hp(st):.1f}x lower"


@check("night sky looks: gradient removed, palettes coloured right, bands match the whole photo")
def _():
    import copy as _copy
    import ir_astro as AS
    img = C.to_gamma(AS.synthetic_sky(1200, 800, seed=9, noise=0.002))

    def run(name, rows=None):
        pr = next(p for p in C.BUILTIN_PRESETS if p["name"].startswith(name))
        p = C.merge_params(_copy.deepcopy(pr["params"]))
        steps = C.build_steps(p, _copy.deepcopy(pr["steps"]))
        sm = cv2.resize(img, (900, 600), interpolation=cv2.INTER_AREA)
        ctx = C.measure(steps, sm, 1200, C.mask_context(p, 1200, 800))
        u = (img * 65535 + 0.5).astype(np.uint16)
        whole = C.run_steps(C.to_float(u), steps, dict(ctx, scale=1.0, full_width=1200, origin=(0, 0)))
        if rows:
            assert np.abs(C.render_full(u, steps, ctx, rows=rows, workers=2) - whole).max() == 0, name
        return whole
    nat = run("Night sky - natural colour, smaller", rows=150)
    L = nat.mean(2)
    corners = [float(np.median(c)) for c in (L[10:90, 10:90], L[10:90, -90:-10], L[-90:-10, 10:90], L[-90:-10, -90:-10])]
    assert max(corners) - min(corners) < 0.04, corners
    before = C.to_gamma(AS.synthetic_sky(1200, 800, seed=9, noise=0.002, nebula=False)).mean(2)
    assert float(before[10:90, 10:90].mean() - before[-90:-10, 10:90].mean()) > 0.02    # there was a gradient
    bg = nat[10:90, 10:90].reshape(-1, 3).mean(0)
    assert bg.max() - bg.min() < 0.03, f"sky not neutral {bg}"
    hoo = run("Nebula - HOO", rows=200)
    cy, cx = 400 + int(0.05 * 1280), 600 + int(0.1 * 1920)
    core = hoo[cy - 5:cy + 5, cx - 5:cx + 5].reshape(-1, 3).mean(0)
    ring = hoo[cy - 5:cy + 5, cx + 170:cx + 180].reshape(-1, 3).mean(0)
    assert core[2] > core[0] * 0.8 and ring[0] > ring[2] * 1.5, (core, ring)
    fx = run("Nebula - Foraxx", rows=200)
    assert fx[cy - 5:cy + 5, cx + 170:cx + 180].reshape(-1, 3).mean(0)[1] > ring[1], "Foraxx should add gold"
    ha = run("Nebula - H-alpha")
    assert np.abs(ha[..., 0] - ha[..., 1]).max() < 1e-3
    return f"sky corners within {max(corners) - min(corners):.3f}"


@check("combine tab: stack night-sky frames and save (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    import ir_astro as AS
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil.app import MainWindow
    d = TMP / "stack"
    d.mkdir(exist_ok=True)
    files = []
    for i in range(4):
        f = d / f"SKY_{i}.png"
        fr = AS.synthetic_sky(600, 400, seed=6, shift=(i * 4.0, i * 2.5), turn=i * 0.3, trail=(i == 1))
        cv2.imwrite(str(f), cv2.cvtColor((C.to_gamma(fr) * 65535 + 0.5).astype(np.uint16), cv2.COLOR_RGB2BGR))
        files.append(str(f))
    out = d / "stacked.tif"
    w = MainWindow()
    real = QtWidgets.QFileDialog.getSaveFileName
    try:
        cb = w.combine
        cb.stack_list.clear()
        for f in files:
            cb.stack_list.addItem(f)
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(out), ""))
        cb.run_stack()
        t = time.time()
        while cb.busy and time.time() - t < 60:
            app.processEvents()
            time.sleep(0.02)
        assert out.is_file(), cb.stack_notes.text()
        assert "Stacked 4 of 4" in cb.stack_notes.text(), cb.stack_notes.text()
        img = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
        assert img.dtype == np.uint16 and img.shape[:2] == (400, 600)
    finally:
        QtWidgets.QFileDialog.getSaveFileName = real
        w.combine.stack_list.clear()
        w.combine._remember()
        w.server.close()
        w.deleteLater()
        app.processEvents()


@check("NDVI: plants score high, soil low, water below zero; colour scales; bands match")
def _():
    import copy as _copy
    import ir_ndvi as NV
    lin = np.zeros((300, 400, 3), np.float32)
    lin[:100] = (0.15, 0.20, 0.38)                # sky
    lin[100:220, :200] = (0.55, 0.30, 0.06)       # healthy leaves (blue + IR filter: red pixels = NIR)
    lin[100:220, 200:300] = (0.35, 0.25, 0.12)    # stressed plants
    lin[100:220, 300:] = (0.24, 0.20, 0.17)       # soil
    lin[220:] = (0.04, 0.06, 0.09)                # water
    img = C.to_gamma(lin)
    v = NV.ndvi(img)
    leaves, stressed, soil, water = (float(np.median(v[sl])) for sl in (np.s_[100:220, :200], np.s_[100:220, 200:300],
                                                                        np.s_[100:220, 300:], np.s_[220:]))
    assert leaves > 0.6 and leaves > stressed > soil > 0 > water, (leaves, stressed, soil, water)
    # red + IR filter: blue pixels = NIR, red pixels = red + NIR
    lin2 = np.zeros((50, 50, 3), np.float32)
    lin2[..., 2], lin2[..., 0] = 0.5, 0.56        # NIR 0.5, red 0.06
    assert NV.ndvi(C.to_gamma(lin2), "red").mean() > 0.7
    pr = next(p for p in C.BUILTIN_PRESETS if p["name"].startswith("NDVI plant health - brown"))
    steps = C.build_steps(C.merge_params(_copy.deepcopy(pr["params"])), _copy.deepcopy(pr["steps"]))
    ctx = C.measure(steps, img, 400)
    out = C.run_steps(img, steps, dict(ctx, scale=1.0, full_width=400, origin=(0, 0)))
    g = out[100:220, :200].reshape(-1, 3).mean(0)
    s_ = out[100:220, 300:].reshape(-1, 3).mean(0)
    assert g[1] > g[0] and g[1] > g[2], f"healthy leaves should be green {g}"
    assert s_[0] > s_[2], f"soil should be brown {s_}"
    u = (img * 65535 + 0.5).astype(np.uint16)
    assert np.abs(C.render_full(u, steps, ctx, rows=70, workers=2) -
                  C.run_steps(C.to_float(u), steps, dict(ctx, scale=1.0, full_width=400, origin=(0, 0)))).max() == 0
    leg = NV.legend("fastie", -0.2, 0.9)
    assert leg.shape == (60, 600, 3)
    return f"leaves {leaves:+.2f}, stressed {stressed:+.2f}, soil {soil:+.2f}, water {water:+.2f}"


@check("film looks: LomoChrome colour shifts, skin and greys kept, grain and halation match in bands")
def _():
    import copy as _copy

    def look(name, img, rows=None):
        pr = next(p for p in C.BUILTIN_PRESETS if p["name"].startswith(name))
        steps = C.build_steps(C.merge_params(_copy.deepcopy(pr["params"])), _copy.deepcopy(pr["steps"]))
        w = img.shape[1]
        ctx = C.measure(steps, img, w)
        whole = C.run_steps(img, steps, dict(ctx, scale=1.0, full_width=w, origin=(0, 0)))
        if rows:
            u = (img * 65535 + 0.5).astype(np.uint16)
            full = C.render_full(u, steps, ctx, rows=rows, workers=2)
            ref = C.run_steps(C.to_float(u), steps, dict(ctx, scale=1.0, full_width=w, origin=(0, 0)))
            assert np.abs(full - ref).max() == 0, name + ": bands differ"
        return whole
    cols = {"green": (0.2, 0.6, 0.15), "blue": (0.15, 0.25, 0.8), "yellow": (0.9, 0.85, 0.15),
            "red": (0.8, 0.1, 0.1), "skin": (0.85, 0.65, 0.52), "grey": (0.5, 0.5, 0.5)}
    chart = np.zeros((60, 60 * len(cols), 3), np.float32)
    for i, c in enumerate(cols.values()):
        chart[:, i * 60:(i + 1) * 60] = c
    out = look("Film - LomoChrome Purple (ISO 100", chart)
    got = {k: out[20:40, i * 60 + 20:i * 60 + 40].reshape(-1, 3).mean(0) for i, k in enumerate(cols)}
    g, b, y, r, sk, gr = (got[k] for k in ("green", "blue", "yellow", "red", "skin", "grey"))
    assert g[0] > g[1] and g[2] > g[1], f"green should turn purple {g}"
    assert b[1] > b[0] and b[1] > b[2] * 0.9, f"blue should turn green {b}"
    assert y[0] > y[1] and y[2] > y[1], f"yellow should turn pink {y}"
    assert r[0] > 2 * r[1] and r[0] > 2 * r[2], f"red should stay red {r}"
    hue = lambda c: float(cv2.cvtColor(np.clip(c, 0, 1).reshape(1, 1, 3).astype(np.float32), cv2.COLOR_RGB2HSV)[0, 0, 0])
    assert abs(((hue(sk) - hue(np.array(cols["skin"])) + 180) % 360) - 180) < 12, "skin should stay natural"
    assert gr.max() - gr.min() < 0.04, f"grey should stay grey {gr}"
    tq = look("Film - LomoChrome Turquoise", chart)
    rt = tq[20:40, 3 * 60 + 20:3 * 60 + 40].reshape(-1, 3).mean(0)
    bt = tq[20:40, 60 + 20:60 + 40].reshape(-1, 3).mean(0)
    assert rt[2] > rt[0] and bt[0] > bt[2], f"Turquoise: red to blue {rt}, blue to gold {bt}"
    # grain and halation: the same in bands as on the whole photo, and fixed to the photo
    pic = C.to_float(scene(500, 340, 8))
    pic[100:110, 200:210] = 1.0                       # a bright light for the halation
    look("Film - CineStill 800T", pic, rows=60)
    look("Film - Kodak Tri-X", pic, rows=45)
    import ir_film as FM
    a = FM.op_grain(pic, {"full_width": 500, "scale": 1.0, "origin": (0, 0)})
    b2 = FM.op_grain(pic[50:150, 100:300], {"full_width": 500, "scale": 1.0, "origin": (100, 50)})
    assert np.abs(a[50:150, 100:300] - b2).max() < 1e-5, "grain must stay put in a crop"
    return f"green {np.round(g, 2)}, blue {np.round(b, 2)}"


@check("brush masks: painted where drawn, erase works, follow a crop, same in strips")
def _():
    img = (C.to_float(scene(800, 600, 19)) * 0.6 + 0.2).astype(np.float32)
    u16 = (img * 65535).astype(np.uint16)
    strokes = [{"pts": [[-300, 0], [-100, 0], [100, 0]], "r": 40, "feather": 0.4, "strength": 1.0},
               {"pts": [[-100, 0]], "r": 30, "feather": 0.1, "strength": 1.0, "erase": True}]
    adj = {"name": "b", "on": True, "shapes": [{"type": "brush", "strokes": strokes}], "exposure": 1.0}
    p = dict(C.default_params(), local=[adj], spots_ref=[800, 600])
    steps = C.build_steps(p)
    ctx = C.measure(steps, cv2.resize(img, (400, 300)), 800)
    ctx.update(C.mask_context(p, 800, 600))
    out = C.render_full(u16, steps, ctx, rows=70)
    src = C.to_float(u16)
    assert out[300, 150].mean() > src[300, 150].mean() + 0.1, "painted stroke brightened"
    assert abs(out[300, 300].mean() - src[300, 300].mean()) < 0.01, "erased part untouched"
    assert abs(out[100, 400].mean() - src[100, 400].mean()) < 0.01, "outside untouched"
    whole = C.run_steps(src, steps, dict(ctx, scale=1.0, full_width=800, origin=(0, 0)))
    assert float(np.abs(whole - out).max()) < 1e-4
    pc = dict(p, crop=[0.0, 0.25, 0.5, 0.75])
    work = C.prepare(u16, pc)
    ctx2 = C.measure(C.build_steps(pc), cv2.resize(C.to_float(work), (200, 150)), work.shape[1])
    ctx2.update(C.mask_context(pc, 800, 600))
    out2 = C.render_full(work, C.build_steps(pc), ctx2)
    assert abs(out2[150, 150].mean() - out[300, 150].mean()) < 0.01, "brush follows the crop"


@check("develop tab: brush tool paints, erases, undoes, keeps strokes per photo (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil.app import MainWindow

    def wait(cond, secs=30):
        t = time.time()
        while time.time() - t < secs:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return False
    d = TMP / "devbrush"
    d.mkdir(exist_ok=True)
    f = d / "BRUSH_01.png"
    cv2.imwrite(str(f), cv2.cvtColor(scene(900, 600, 23), cv2.COLOR_RGB2BGR))
    w = MainWindow()
    try:
        dv = w.develop
        dv.load(f)
        assert wait(lambda: not dv.loading and dv.base is not None)
        dv.add_adjustment("brush")
        assert dv.canvas.tool is dv.brush_tool and dv.paint_btn.isChecked()
        assert dv.brush_radius_view() > 1
        dv.brush_stroke_done([(100, 300), (250, 300), (400, 310)], False)
        dv.brush_stroke_done([(250, 300)], True)
        sh = dv._brush_shape()
        assert sh and len(sh["strokes"]) == 2 and sh["strokes"][1]["erase"]
        assert abs(sh["strokes"][0]["pts"][0][0] - (100 - 450)) < 2, sh["strokes"][0]["pts"][0]
        dv.brush_undo()
        assert len(dv._brush_shape()["strokes"]) == 1
        dv._adj_slider("exposure", 1.0, False)
        dv.show_mask_chk.setChecked(True)
        assert wait(lambda: dv.src is not None)
        dv.toggle_brush_tool(False)
        assert dv.canvas.tool is None and not dv.paint_btn.isChecked()
        dv.brush_clear()
        assert dv._brush_shape() is None
    finally:
        w.develop.flush_settings()
        w.server.close()
        w.deleteLater()
        app.processEvents()


@check("HDR merge and panorama: shadows and highlights kept, overlapping photos stitched")
def _():
    from unveil import combine as CB
    base = C.to_linear(C.to_float(scene(600, 400, 5)))
    ramp = np.exp(np.linspace(np.log(0.03), np.log(6), 600, dtype=np.float32))[None, :, None]
    rad = base * ramp
    frames = []
    for ev, sh in ((-2, (3, -2)), (0, (0, 0)), (2, (-4, 3))):
        f = cv2.warpAffine(np.clip(rad * 2.0 ** ev, 0, 1), np.float32([[1, 0, sh[0]], [0, 1, sh[1]]]), (600, 400),
                           borderMode=cv2.BORDER_REFLECT)
        frames.append(C.to_gamma(f))
    out, notes = CB.hdr_merge([frames[2], frames[0], frames[1]])          # any order
    clipped = lambda x: float((x.max(2) > 0.99).mean())
    assert clipped(out) < 0.3 * clipped(frames[1]), (clipped(out), clipped(frames[1]))
    g = lambda x: float(np.std(x[60:340, 20:130].mean(2) - cv2.GaussianBlur(x[60:340, 20:130].mean(2), (0, 0), 3)))
    assert g(out) > g(frames[0]) * 1.5, "shadow detail from the bright frame"
    assert sum("lined up (match" in n for n in notes) == 2, notes
    big = C.to_float(scene(1500, 500, 12))
    pano, pn = CB.pano_stitch([big[:, 0:700], big[:, 400:1100], big[:, 800:1500]], "scans")
    assert pano.shape[1] > 1300 and pano.shape[0] > 430, pano.shape
    return f"clipped {clipped(frames[1]) * 100:.0f}% -> {clipped(out) * 100:.1f}%, panorama {pano.shape[1]}x{pano.shape[0]}"


@check("develop tab: video start/end kept with its settings, Apply to more photos, smooth dragging (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil import develop_store as DS
    from unveil.app import MainWindow

    def wait(cond, secs=30):
        t = time.time()
        while time.time() - t < secs:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return False
    d = TMP / "devtrim"
    d.mkdir(exist_ok=True)
    src = d / "DSC_0960.AVI"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 24, (320, 240))
    for i in range(48):
        vw.write(np.full((240, 320, 3), 4 * i, np.uint8))
    vw.release()
    ph = d / "IMG_0100.png"
    cv2.imwrite(str(ph), cv2.cvtColor(scene(600, 400, 3), cv2.COLOR_RGB2BGR))
    w = MainWindow()
    try:
        dv = w.develop
        dv.load(src)
        assert wait(lambda: not dv.loading and dv.is_video())
        dv.vid_slider.setValue(12)
        dv._set_trim(0)
        dv.vid_slider.setValue(30)
        dv._set_trim(1)
        assert dv.trim() == [12, 30] and "saves" in dv.trim_lbl.text(), dv.trim()
        dv.flush_settings()
        assert (DS.get(src) or {}).get("trim") == [12, 30], DS.get(src)
        dv.load(ph)
        assert wait(lambda: not dv.loading and not dv.is_video())
        assert dv.trim() is None
        dv._trims.clear()
        dv.load(src)
        assert wait(lambda: not dv.loading and dv.is_video())
        assert dv.trim() == [12, 30], "the cut wasn't remembered"
        dv._set_trim(None)
        assert dv.trim() is None
        # Apply to more photos: nothing selected -> the Library opens on the photo's folder
        dv.load(ph)
        assert wait(lambda: not dv.loading and dv.src is not None)
        w.library.grid.clearSelection()
        dv.batch_more()
        assert w.library.folder == d
        # dragging stays smooth: slow quick previews get coarser, quick ones finer again
        dv._quick_q = 2
        dv._adapt_quick(0.2)
        dv._adapt_quick(0.2)
        assert dv._quick_q == 4, dv._quick_q
        dv._adapt_quick(0.08)
        assert dv._quick_q == 4, "flapped back too soon"
        dv._adapt_quick(0.01)
        dv._adapt_quick(0.01)
        assert dv._quick_q == 2, dv._quick_q
    finally:
        w.server.close()
        w.deleteLater()
        app.processEvents()


@check("combine tab: HDR and panorama sections save a photo (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil.app import MainWindow
    d = TMP / "multi"
    d.mkdir(exist_ok=True)
    big = scene(1200, 400, 31)
    pano_files, hdr_files = [], []
    for i, (a, b) in enumerate(((0, 560), (320, 880), (640, 1200))):
        f = d / f"PANO_{i}.png"
        cv2.imwrite(str(f), cv2.cvtColor(big[:, a:b], cv2.COLOR_RGB2BGR))
        pano_files.append(str(f))
    for i, g in enumerate((0.35, 1.0, 2.4)):
        f = d / f"HDR_{i}.png"
        cv2.imwrite(str(f), cv2.cvtColor(np.clip(big[:, :560].astype(np.float32) * g, 0, 255).astype(np.uint8),
                                         cv2.COLOR_RGB2BGR))
        hdr_files.append(str(f))
    w = MainWindow()
    real = QtWidgets.QFileDialog.getSaveFileName
    try:
        cb = w.combine
        for key, files in (("hdr", hdr_files), ("pano", pano_files)):
            out = d / f"{key}_out.tif"
            cb.multi[key]["list"].clear()
            for f in files:
                cb.multi[key]["list"].addItem(f)
            if key == "pano":
                cb.multi[key]["mode"].setCurrentText("Flat scan / mosaic (camera moved)")
            QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, o=out, **k: (str(o), ""))
            cb.run_multi(key)
            t = time.time()
            while cb.busy and time.time() - t < 60:
                app.processEvents()
                time.sleep(0.02)
            assert out.is_file(), cb.multi[key]["notes"].text()
    finally:
        QtWidgets.QFileDialog.getSaveFileName = real
        for m in w.combine.multi.values():
            m["list"].clear()
        w.combine._remember()
        w.server.close()
        w.deleteLater()
        app.processEvents()


@check("combine tab: night burst section merges and saves; settings remembered (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil.app import MainWindow
    from unveil import combine as CBm
    import ir_hotpixel_fix as Hm
    d = TMP / "burst_tab"
    d.mkdir(exist_ok=True)
    files = []
    for i in range(3):
        f = d / f"DSC_90{i}.NEF"
        f.write_bytes(b"not really a raw file")
        files.append(str(f))
    out = d / "burst_out.tif"
    seen = {}

    def fake_run(paths, mp=None, size=1.0, noise="Normal", raw_wb="as-shot", sharpen=True, motion=True,
                 progress=None, stop=None):
        seen.update(paths=list(paths), size=size, noise=noise, motion=motion, sharpen=sharpen)
        if progress:
            progress(0.5)
        return (scene(300, 200, 3).astype(np.uint16) * 257), ["Merged 3 of 3 shots"]
    w = MainWindow()
    real_save, real_run, real_raw = QtWidgets.QFileDialog.getSaveFileName, CBm.burst_run, Hm.is_raw
    try:
        cb = w.combine
        CBm.burst_run = fake_run
        Hm.is_raw = lambda p: True
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(out), ""))
        cb.burst_list.clear()
        for f in files:
            cb.burst_list.addItem(f)
        cb.burst_size.setCurrentText("2 x larger (most detail, big files)")
        cb.burst_noise.setCurrentText("High quality (slower)")
        cb.run_burst()
        t = time.time()
        while cb.busy and time.time() - t < 30:
            app.processEvents()
            time.sleep(0.02)
        assert out.is_file(), cb.burst_notes.text()
        assert seen["size"] == 2.0 and seen["noise"] == "High quality (slower)" and len(seen["paths"]) == 3, seen
        st = core.load_state().get("combine", {})
        assert st.get("burst_size", "").startswith("2 x") and len(st.get("burst", [])) == 3, st
    finally:
        QtWidgets.QFileDialog.getSaveFileName = real_save
        CBm.burst_run, Hm.is_raw = real_run, real_raw
        w.combine.burst_list.clear()
        w.combine._remember()
        w.server.close()
        w.deleteLater()
        app.processEvents()
    return "saved; size and noise choices passed on"


@check("night sky: dark and flat frames remove warm pixels, amp glow and vignetting")
def _():
    import ir_astro as AS
    h, w = 400, 600
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vig = (1 - 0.45 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2)[..., None]
    pattern = np.zeros((h, w, 3), np.float32)
    pattern.reshape(-1, 3)[rng.integers(0, h * w, 200)] = 0.2
    pattern += (0.02 * np.exp(-((xx - w) ** 2 + (yy - h) ** 2) / (2 * 100 ** 2)))[..., None]
    fr = {}
    for i in range(5):
        sky = AS.synthetic_sky(w, h, seed=7, shift=(i * 2.0, -i * 1.5), noise=0.004, gradient=False)
        fr[f"L{i}"] = np.clip(sky * vig + pattern + 0.003 + rng.normal(0, .002, sky.shape).astype(np.float32), 0, 1)
        fr[f"D{i}"] = np.clip(pattern + 0.003 + rng.normal(0, .002, (h, w, 3)).astype(np.float32), 0, 1)
        fr[f"F{i}"] = np.clip(0.6 * vig + rng.normal(0, .004, (h, w, 3)).astype(np.float32), 0, 1)
    load = lambda k: C.to_gamma(fr[k])
    L = [f"L{i}" for i in range(5)]
    truth = AS.synthetic_sky(w, h, seed=7, noise=0.0, gradient=False)
    plain = C.to_linear(AS.stack(L, load)[0])
    out, notes = AS.stack(L, load, darks=[f"D{i}" for i in range(5)], flats=[f"F{i}" for i in range(5)])
    cal = C.to_linear(out)
    corner = lambda x: float(np.median(x[15:80, 15:80, 1]) / np.median(truth[15:80, 15:80, 1]))
    assert corner(plain) < 0.85 and abs(corner(cal) - 1) < 0.05, (corner(plain), corner(cal))
    glow = float(np.median(cal[-60:-15, -60:-15, 0] - truth[-60:-15, -60:-15, 0]))
    assert abs(glow) < 0.002, glow
    assert "dark frames subtracted" in notes[0] and "flats" in notes[0], notes[0]
    return f"corners {corner(plain):.2f} -> {corner(cal):.2f} of true brightness"


@check("library: similar photos grouped, sharpest picked, different scenes kept apart")
def _():
    from unveil import library as LB
    imgs = {}
    for k in range(4):
        b = scene(600, 400, 50 + k)
        imgs[f"s{k}_a"] = b
        M = np.float32([[1, 0, 5], [0, 1, -3]])
        imgs[f"s{k}_b"] = cv2.GaussianBlur(cv2.warpAffine(b, M, (600, 400), borderMode=cv2.BORDER_REFLECT), (0, 0), 2)
        imgs[f"s{k}_c"] = np.clip(b.astype(np.int16) + 15, 0, 255).astype(np.uint8)
    for k in range(12):
        imgs[f"u{k}"] = scene(600, 400, 80 + k)
    t = time.time()
    gs = LB.similar_groups(list(imgs), lambda p: imgs[p])
    secs = time.time() - t
    got = sorted(sorted(d["path"] for d in g) for g in gs)
    want = [[f"s{k}_a", f"s{k}_b", f"s{k}_c"] for k in range(4)]
    assert got == want, got
    for g in gs:
        assert not g[0]["path"].endswith("_b") and g[-1]["path"].endswith("_b"), [(d["path"], d["sharp"]) for d in g]
        assert sum(d["best"] for d in g) == 1
    strict = LB.similar_groups(list(imgs), lambda p: imgs[p], "Identical or near-identical")
    assert all(len(g) <= 3 for g in strict)
    return f"{len(gs)} sets in {len(imgs)} photos, {secs:.2f} s"


@check("library tab: find similar photos and reject all but the sharpest (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil import library as LB
    from unveil.app import MainWindow
    d = TMP / "similar"
    d.mkdir(exist_ok=True)
    b = scene(600, 400, 61)
    shots = {"DSC_1001.jpg": b, "DSC_1002.jpg": cv2.GaussianBlur(b, (0, 0), 2.2),
             "DSC_1003.jpg": np.clip(b.astype(np.int16) + 12, 0, 255).astype(np.uint8),
             "DSC_1004.jpg": scene(600, 400, 62)}
    for n, im in shots.items():
        cv2.imwrite(str(d / n), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    w = MainWindow()
    real = QtWidgets.QMessageBox.question
    try:
        lib = w.library
        lib.open_folder(d)
        t = time.time()
        while len(getattr(lib, "entries", [])) < 4 and time.time() - t < 30:
            app.processEvents()
            time.sleep(0.02)
        lib.find_similar()
        t = time.time()
        while (lib.sim_busy or not lib.sim) and time.time() - t < 60:
            app.processEvents()
            time.sleep(0.02)
        assert len(lib.sim_groups) == 1 and len(lib.sim_groups[0]) == 3, lib.sim_lbl.text()
        assert lib.show_box.currentText().startswith("Similar") and len(lib.view) == 3
        QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
        lib.grid.clearSelection()
        lib.reject_similar()
        rated = {n: LB.read_sidecar(d / n)[0] for n in shots}
        assert sum(1 for v in rated.values() if v == -1) == 2 and rated["DSC_1002.jpg"] == -1, rated
        assert rated["DSC_1004.jpg"] != -1, rated
        assert all((d / n).is_file() for n in shots)
    finally:
        QtWidgets.QMessageBox.question = real
        w.library.show_box.setCurrentIndex(0)
        w.server.close()
        w.deleteLater()
        app.processEvents()
    return f"kept {[n for n, v in rated.items() if v != -1]}"


@check("library tab: folder tree shows the new folders after a card import (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil.app import MainWindow
    root = TMP / "lib_refresh"
    card = TMP / "lib_refresh_card" / "DCIM" / "105NCD90"
    for f in (root / "Unprocessed" / "100NCD90", card):
        f.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        cv2.imwrite(str(card / f"DSC_{900 + i}.jpg"), cv2.cvtColor(scene(300, 200, 70 + i), cv2.COLOR_RGB2BGR))
    w = MainWindow()
    real = QtWidgets.QMessageBox.question
    try:
        lib = w.library
        lib.set_root(str(root))
        lib.open_folder(root / "Unprocessed" / "100NCD90")
        t = time.time()
        while time.time() - t < 2:                     # let the folder model read the tree first
            app.processEvents()
            time.sleep(0.02)
        QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
        lib._import_opts = (str(root / "Unprocessed"), None, False)
        from unveil import library as LB
        todo, dup = LB.plan_import([str(card)], str(root / "Unprocessed"))
        lib._import_planned(todo, dup)
        new = root / "Unprocessed" / "105NCD90"
        t = time.time()
        while (lib.importing or lib.folder != new) and time.time() - t < 30:
            app.processEvents()
            time.sleep(0.02)
        assert lib.folder == new, f"opened {lib.folder}"
        ix = lib.fs.index(str(new))
        assert ix.isValid() and lib.tree.currentIndex() == ix, "new folder not selected in the tree"
        assert lib.tree.isExpanded(ix.parent()), "parent folder not opened"
        t = time.time()
        while len(getattr(lib, "entries", [])) < 3 and time.time() - t < 30:
            app.processEvents()
            time.sleep(0.02)
        assert len(lib.entries) == 3, len(lib.entries)
        # a folder made behind the tree's back shows up after refresh_folders, open folders stay open
        extra = root / "Unprocessed" / "106NCD90"
        extra.mkdir()
        lib.refresh_folders()
        assert lib.fs.index(str(extra)).isValid() and lib.folder == new
        assert lib.tree.isExpanded(lib.fs.index(str(root / "Unprocessed")))
    finally:
        QtWidgets.QMessageBox.question = real
        w.server.close()
        w.deleteLater()
        app.processEvents()
    return "105NCD90 shown and opened after import"


@check("library tab: right-click sets the filter tag of every selected photo (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil import library as LB
    from unveil.app import MainWindow
    d = TMP / "tagmenu"
    d.mkdir(exist_ok=True)
    names = [f"DSC_{1100 + i}.jpg" for i in range(4)]
    for i, n in enumerate(names):
        cv2.imwrite(str(d / n), cv2.cvtColor(scene(300, 200, 80 + i), cv2.COLOR_RGB2BGR))
    w = MainWindow()
    try:
        lib = w.library
        w.resize(1400, 900)
        w.show()
        lib.open_folder(d)
        t = time.time()
        while len(getattr(lib, "entries", [])) < 4 and time.time() - t < 30:
            app.processEvents()
            time.sleep(0.02)
        items = [lib.grid.item(i) for i in range(lib.grid.count())]
        by_name = {Path(lib._entry(it)["path"]).name: it for it in items}
        lib.grid.clearSelection()
        for n in names[:3]:
            by_name[n].setSelected(True)
        pos = lib.grid.visualItemRect(by_name[names[1]]).center()
        lib._grid_menu(pos)
        acts = {a.text(): a for a in lib._menu.actions()}
        assert acts and next(iter(acts)).startswith("Filter for 3 photos"), list(acts)
        acts[LB.FILTERS["720"][0]].trigger()
        lib._menu.close()
        got = {n: LB.tags().get(d / n) for n in names}
        assert all(got[n] == "720" for n in names[:3]) and got[names[3]] != "720", got
        # mixed selection is shown as such; right-click on a photo outside the selection picks just it
        by_name[names[3]].setSelected(True)
        lib._grid_menu(pos)
        assert any("mixed" in a.text() for a in lib._menu.actions())
        lib._menu.close()
        lib.grid.clearSelection()
        by_name[names[0]].setSelected(True)
        lib._grid_menu(lib.grid.visualItemRect(by_name[names[2]]).center())
        assert [Path(e["path"]).name for e in lib._selected()] == [names[2]]
        acts = {a.text(): a for a in lib._menu.actions()}
        assert acts[LB.FILTERS["720"][0]].isChecked()
        acts[LB.FILTERS[""][0]].trigger()
        lib._menu.close()
        assert not LB.tags().get(d / names[2]) and LB.tags().get(d / names[0]) == "720"
    finally:
        w.server.close()
        w.deleteLater()
        app.processEvents()
    return "3 photos tagged 720nm in one go; mixed selection flagged; untag works"


@check("start-up: splash shows first, steps through loading, then closes on the window (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    import subprocess
    # importing the splash module must not load the heavy parts (so it can appear before them)
    code = ("import sys; sys.path.insert(0, r'%s'); import unveil.boot; "
            "print(sorted(m for m in ('numpy', 'cv2', 'ir_color', 'ir_hotpixel_fix', 'unveil.core') "
            "if m in sys.modules))") % HERE.parent
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "[]", out.stdout + out.stderr
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil import boot
    from unveil import core
    from unveil.app import MainWindow
    assert boot.version() == core.VERSION
    sp = boot.Splash()
    sp.show()
    seen, values = [], []

    def step(key, text=None):
        seen.append(key)
        sp.step(key, text)
        values.append(sp.bar.value())
    for k in ("numpy", "engine", "color", "tools", "settings"):
        step(k)
    w = MainWindow(progress=step)
    try:
        step("window")
        assert "Opening the window" in sp.what.text()
        sp.finish(w)
        app.processEvents()
        keys = [k for k, _, _ in boot.STEPS]
        assert seen == keys, f"steps out of order or missing: {seen}"
        assert values == sorted(values) and values[0] == 0 and values[-1] < 1000, values
        assert sp.closed
        summary = sp.summary()
    finally:
        w.server.close()
        w.deleteLater()
        app.processEvents()
    return f"{len(seen)} steps; {summary[-40:]}"


def _ml_store(folder, warm_prob=0.3, n_sess=4, per=40, seed=1):
    """A map-training store filled with made-up photos: random specks plus 30 recurring warm photosites."""
    import os
    import ir_maplearn as ML
    rng = np.random.default_rng(seed)
    W_, H_ = 400, 200
    npx = W_ * H_
    warm = rng.choice(npx, 30, replace=False)
    st = ML.Store(folder / "store")
    t0 = 1.79e9
    for s in range(n_sess):
        for i in range(per):
            p = folder / f"s{s}_{i}.NEF"
            p.write_bytes(b"x" * (i + 1 + 100 * s))
            os.utime(p, (t0 + s * 86400 + i * 30,) * 2)
            iso = 6400 if i % 3 else 400
            lin = rng.choice(npx, 200 if iso == 6400 else 10, replace=False)
            w = warm[rng.random(30) < (warm_prob if iso == 6400 else warm_prob / 4)]
            lin = np.unique(np.r_[lin, w, [10 * W_ + 10]]).astype(np.int32)
            st.add(p, "raw_400x200", lin, np.full(len(lin), 80, np.int16), iso, 0.1)
    st.flush()
    return warm


@check("map training: recurring hot photosites are found, checked on unseen photos, applied and undone")
def _():
    import ir_maplearn as ML
    d = TMP / "maplearn"
    d.mkdir(exist_ok=True)
    perm = np.zeros((200, 400), bool)
    perm[10, 10] = True
    H.save_map(d / "map.npz", {"raw_400x200": perm, "raw_400x200" + H.INTERMITTENT: np.zeros((200, 400), bool)},
               {"made": "test"})
    warm = _ml_store(d)
    st = ML.Store(d / "store")                              # read back from disk
    assert len(st.frames) == 160 and "4 shooting sessions" in st.summary(), st.summary()
    pr = ML.propose(st, H.load_map(d / "map.npz")[0])
    assert pr["ok"], pr["text"]
    inter = pr["maps"]["raw_400x200" + H.INTERMITTENT].ravel()
    found, false = int(inter[warm].sum()), int(inter.sum() - inter[warm].sum())
    assert found >= 28 and false == 0, (found, false, pr["text"])
    bak = ML.apply(pr, d / "map.npz", d / "bak")
    m, meta = H.load_map(d / "map.npz")
    assert int(m["raw_400x200" + H.INTERMITTENT].sum()) == found and m["raw_400x200"][10, 10]
    assert any(k.startswith("learned_") for k in meta) and meta["made"] == "test" and bak.is_file()
    assert ML.undo(d / "map.npz", d / "bak") is not None
    assert int(H.load_map(d / "map.npz")[0]["raw_400x200" + H.INTERMITTENT].sum()) == 0
    # photos with only random specks: nothing is offered
    d2 = TMP / "maplearn_noise"
    d2.mkdir(exist_ok=True)
    _ml_store(d2, warm_prob=0.0, seed=2)
    pr2 = ML.propose(ML.Store(d2 / "store"), H.load_map(d / "map.npz")[0])
    assert not pr2["ok"] and pr2["maps"] is None, pr2["text"]
    # too few sessions: nothing is offered
    d3 = TMP / "maplearn_few"
    d3.mkdir(exist_ok=True)
    _ml_store(d3, n_sess=2, seed=3)
    pr3 = ML.propose(ML.Store(d3 / "store"), H.load_map(d / "map.npz")[0])
    assert not pr3["ok"] and "Not enough" in pr3["text"], pr3["text"]
    return f"{found}/30 recurring photosites found, 0 false; random-only and 2-session stores offer nothing"


@check("map training: Settings section checks, updates and undoes the map (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil import maplearn_panel as MP
    from unveil.app import MainWindow
    d = TMP / "maplearn_ui"
    d.mkdir(exist_ok=True)
    H.save_map(d / "map.npz", {"raw_400x200": np.zeros((200, 400), bool)}, {})
    _ml_store(d / "data")
    real = (MP.store_dir, MP.map_path, QtWidgets.QMessageBox.question)
    MP.store_dir = lambda: d / "data" / "store"
    MP.map_path = lambda: d / "map.npz"
    QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
    w = MainWindow()
    try:
        sec = w.settings_tab.maplearn
        sec._refresh_info()
        assert "160 RAW photos" in sec.info.text(), sec.info.text()

        def wait(cond, secs=30):
            t = time.time()
            while not cond() and time.time() - t < secs:
                app.processEvents()
                time.sleep(0.02)
        sec.start_check()
        wait(lambda: sec.running is None)
        assert sec.apply_btn.isEnabled(), sec.report.toPlainText()
        sec.apply()
        m, _ = H.load_map(d / "map.npz")
        n = int(m["raw_400x200" + H.INTERMITTENT].sum())
        assert n >= 28 and "Map updated" in sec.report.toPlainText() and sec.undo_btn.isEnabled()
        sec.undo()
        assert "raw_400x200" + H.INTERMITTENT not in H.load_map(d / "map.npz")[0]
        # a scan of a folder without RAW photos finishes and reports
        sec.folders.clear()
        sec.folders.addItem(str(d / "empty"))
        (d / "empty").mkdir(exist_ok=True)
        sec.start_scan()
        assert w.busy_tasks() or sec.running is None
        wait(lambda: sec.running is None)
        assert "Read 0 new photos" in sec.report.toPlainText(), sec.report.toPlainText()
    finally:
        MP.store_dir, MP.map_path, QtWidgets.QMessageBox.question = real
        w.server.close()
        w.deleteLater()
        app.processEvents()
    return f"{n} photosites added through the Settings section, then undone"


@check("notifications: long cleaning, blur checks and map training notify; short or switched-off work doesn't (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from unveil import notify as N
    from unveil.app import MainWindow
    real = QtWidgets.QSystemTrayIcon.isSystemTrayAvailable
    QtWidgets.QSystemTrayIcon.isSystemTrayAvailable = staticmethod(lambda: False)   # no real pop-ups in the test
    real_which = N.shutil.which
    N.shutil.which = lambda *a, **k: None
    keep = N.settings()
    w = MainWindow()
    try:
        n = w.notifier
        N.save_settings(enabled=True, min_secs=30, background_only=False)
        # cleaning: one set, long enough, with a blur check
        w.clean._run = {"mode": "fix", "t0": time.time() - 95, "summary": "Finished 40 files in 1 min 35 s.",
                        "flagged": 3}
        w.clean._notify_done("fix")
        assert n.sent and n.sent[-1][0] == "Cleaning finished" and "3 photos flagged" in n.sent[-1][1], n.sent
        assert n.sent[-1][1].count("1 min 35 s") == 1, n.sent[-1][1]       # the time isn't repeated
        # too quick, or an estimate: nothing
        k = len(n.sent)
        w.clean._run = {"mode": "fix", "t0": time.time() - 5, "summary": "Finished 2 files.", "flagged": None}
        w.clean._notify_done("fix")
        w.clean._run = {"mode": "estimate", "t0": time.time() - 500, "summary": "x", "flagged": None}
        w.clean._notify_done("estimate")
        assert len(n.sent) == k, n.sent[k:]
        # a stopped queue warns
        w.clean._run = {"mode": "queue", "t0": time.time() - 300, "summary": "Queue stopped: 1 set finished.",
                        "flagged": None}
        w.clean._notify_done("queue")
        assert n.sent[-1][0] == "Cleaning stopped" and "took 5 min" in n.sent[-1][1], n.sent[-1]
        # blur check (Review) and map training send through the same notifier
        w.review.notice.emit("Blur check finished", "Checked 200 photos: 4 flagged.", 120.0, False)
        w.settings_tab.maplearn.notice.emit("Hot-pixel map training finished", "No changes needed.", 200.0, False)
        assert [t for t, _, _ in n.sent[-2:]] == ["Blur check finished", "Hot-pixel map training finished"]
        # switched off, or "only in the background" with Unveil in front: nothing
        k = len(n.sent)
        N.save_settings(enabled=False)
        w.review.notice.emit("Blur check finished", "x", 500.0, False)
        N.save_settings(enabled=True, background_only=True)
        w.isActiveWindow = lambda: True
        w.review.notice.emit("Blur check finished", "x", 500.0, False)
        assert len(n.sent) == k, n.sent[k:]
        assert w.settings_tab.notify_box.on.isChecked() is not None
    finally:
        QtWidgets.QSystemTrayIcon.isSystemTrayAvailable = real
        N.shutil.which = real_which
        N.save_settings(**keep)
        w.server.close()
        w.deleteLater()
        app.processEvents()
    return f"{len(n.sent)} notifications sent as expected; quick, estimate and switched-off work stayed quiet"


@check("every built-in look copes with black, white, flat, dark and tiny photos")
def _():
    import warnings
    imgs = {"black": np.zeros((40, 60, 3), np.float32), "white": np.ones((40, 60, 3), np.float32),
            "tiny": np.random.default_rng(0).random((3, 2, 3)).astype(np.float32),
            "1 px": np.full((1, 1, 3), 0.4, np.float32), "grey": np.full((50, 50, 3), 0.5, np.float32),
            "dark": np.random.default_rng(2).random((64, 96, 3)).astype(np.float32) * 0.01}
    bad = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for pr in C.BUILTIN_PRESETS:
            p = C.merge_params(pr.get("params") or {})
            steps = C.build_steps(p, pr.get("steps") or [], 1.0)
            for k, im in imgs.items():
                try:
                    ctx = C.measure(steps, im, im.shape[1], C.mask_context(p, im.shape[1], im.shape[0], None))
                    out = C.render_full((im * 65535).astype(np.uint16), steps, ctx)
                    assert np.isfinite(out).all() and out.min() >= -1e-4 and out.max() <= 1 + 1e-4
                except Exception as e:
                    bad.append(f"{pr['name'][:40]} / {k}: {type(e).__name__} {str(e)[:60]}")
    assert not bad, "; ".join(bad[:6])
    return f"{len(C.BUILTIN_PRESETS)} looks x {len(imgs)} photos"


@check("saving: 16-bit TIFF is exact, smaller and quicker than OpenCV's; readable everywhere")
def _():
    import ir_tiff
    from PIL import Image
    rng = np.random.default_rng(5)
    img = cv2.GaussianBlur(rng.integers(0, 65535, (1200, 1800, 3)).astype(np.float32), (0, 0), 3)
    img = np.clip(img + rng.normal(0, 300, img.shape), 0, 65535).astype(np.uint16)
    a, b = TMP / "fast16.tif", TMP / "cv16.tif"
    t = time.time()
    ir_tiff.write_rgb16(a, img)
    t_fast = time.time() - t
    t = time.time()
    cv2.imwrite(str(b), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    t_cv = time.time() - t
    back = cv2.cvtColor(cv2.imread(str(a), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    assert back.dtype == np.uint16 and np.array_equal(back, img), "not exact"
    with Image.open(a) as im:
        assert im.size == (1800, 1200) and "deflate" in str(im.info.get("compression"))
        im.load()
    for shape in ((1, 1, 3), (5, 7, 3), (33, 9, 3), (40, 30)):
        x = rng.integers(0, 65535, shape).astype(np.uint16)
        ir_tiff.write_rgb16(TMP / "s.tif", x)
        y = cv2.imread(str(TMP / "s.tif"), cv2.IMREAD_UNCHANGED)
        y = y if x.ndim == 2 else cv2.cvtColor(y, cv2.COLOR_BGR2RGB)
        assert np.array_equal(x, y), shape
    # and through the colour engine's save
    f = C.save_result(TMP / "dev16.tif", img.astype(np.float32) / 65535)
    assert np.array_equal(cv2.cvtColor(cv2.imread(str(f), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB), img)
    sa, sb = a.stat().st_size, b.stat().st_size
    assert sa < sb, (sa, sb)
    return f"{sa / 1e6:.1f} MB in {t_fast:.2f}s vs OpenCV {sb / 1e6:.1f} MB in {t_cv:.2f}s"


@check("cleaning: faster impulse clamp, render and noise reduction give the same photo")
def _():
    rng = np.random.default_rng(9)
    mosaic = np.clip(cv2.GaussianBlur(rng.normal(3000, 800, (600, 900)), (0, 0), 2) +
                     rng.normal(0, 40, (600, 900)), 0, 4095).astype(np.uint16)
    ys, xs = rng.integers(2, 598, 300), rng.integers(2, 898, 300)
    mosaic[ys, xs] = 4095                               # isolated spikes
    mosaic[300:303, 400:403] = 4095                     # a real bright point (several photosites)
    m = mosaic.copy()
    H.clamp_impulses(m)
    assert (m[ys, xs] < 4095).mean() > 0.9, "spikes kept"
    assert (m[300:303, 400:403] == 4095).all(), "real light removed"
    # reference: the plain one-plane-at-a-time version
    src = mosaic.astype(np.float32)
    ref = mosaic.copy()
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    score = np.zeros(src.shape, np.float32)
    parts = {}
    for i in (0, 1):
        for j in (0, 1):
            p = np.ascontiguousarray(src[i::2, j::2])
            pad = cv2.copyMakeBorder(p, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
            ph, pw = p.shape
            nb = np.sort(np.stack([pad[1 + dy:1 + dy + ph, 1 + dx:1 + dx + pw]
                                   for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]), 0)
            med = 0.5 * (nb[3] + nb[4])
            noise = 1.25 * cv2.blur(np.abs(p - med), (15, 15)) + 1.0
            score[i::2, j::2] = (p - med) / noise
            parts[(i, j)] = (p, nb[1], nb[6], noise)
    up = cv2.dilate(score, k, borderType=cv2.BORDER_REFLECT_101)
    dn = -cv2.dilate(-score, k, borderType=cv2.BORDER_REFLECT_101)
    for (i, j), (p, lo_l, hi_l, noise) in parts.items():
        q = p.copy()
        hi = (p - hi_l > 2.5 * noise) & (up[i::2, j::2] < 3.0)
        lo = (lo_l - p > 2.5 * noise) & (dn[i::2, j::2] > -3.0)
        q[hi] = hi_l[hi]
        q[lo] = lo_l[lo]
        ref[i::2, j::2] = np.round(q).astype(np.uint16)
    assert np.array_equal(m, ref), int((m != ref).sum())
    rgb = cv2.cvtColor(m, cv2.COLOR_BayerGR2RGB) * 16
    a = H.denoise(rgb, 1.0, 1.0)
    b = H.denoise(rgb, 1.0, 1.0)
    assert np.array_equal(a, b) and a.dtype == np.uint16
    assert float(np.std(a.astype(np.float32) - cv2.GaussianBlur(a, (0, 0), 3))) < \
        float(np.std(rgb.astype(np.float32) - cv2.GaussianBlur(rgb, (0, 0), 3)))
    return "same result as the one-plane-at-a-time version"


@check("CPU cores: shared between photos and threads; noise reduction the same on any number of cores")
def _():
    import os as _os
    real_cpu, real_mem = _os.cpu_count, H.available_memory_gb
    try:
        _os.cpu_count = lambda: 16
        H.available_memory_gb = lambda: 64.0
        raws = [Path(f"DSC_{i:04d}.NEF") for i in range(40)]
        assert H.plan_cores(raws) == (15, 1)                     # big batch: one photo per core
        assert H.plan_cores(raws[:3]) == (3, 5)                  # few photos: more cores each
        assert H.plan_cores(raws[:1]) == (1, 15)
        assert H.plan_cores(raws, cpu_cores=4) == (4, 1)         # the user's limit
        assert H.plan_cores(raws[:1], cpu_cores=4) == (1, 4)
        assert H.plan_cores(raws, workers=2, cpu_cores=8) == (2, 4)
        assert H.plan_cores(raws, cpu_cores=99) == (16, 1)
        H.available_memory_gb = lambda: 5.0                      # memory for 2 RAWs at once
        assert H.plan_cores(raws) == (2, 7), H.plan_cores(raws)
    finally:
        _os.cpu_count, H.available_memory_gb = real_cpu, real_mem
    rng = np.random.default_rng(4)
    img = np.clip(cv2.GaussianBlur(rng.random((1500, 1100, 3)).astype(np.float32), (0, 0), 4) * 50000 +
                  rng.normal(0, 900, (1500, 1100, 3)), 0, 65535).astype(np.uint16)
    one = H.denoise(img, 1.0, 1.0, threads=1)
    t = time.time()
    for th in (2, 3, 8):
        assert np.array_equal(one, H.denoise(img, 1.0, 1.0, threads=th)), th
    small = img[:70, :90].copy()
    assert np.array_equal(H.denoise(small, 1, 1, threads=1), H.denoise(small, 1, 1, threads=8))
    return f"same result on 1, 2, 3 and 8 cores ({(time.time() - t) / 3:.2f}s each)"


@check("graphics card: the guided filter matches the processor; the card is used only when asked")
def _():
    import ir_gpu
    import ir_retouch as R
    keep = dict(ir_gpu._STATE)
    rng = np.random.default_rng(6)
    g = cv2.GaussianBlur(rng.random((2000, 1500)).astype(np.float32), (0, 0), 2)
    p = rng.random((2000, 1500)).astype(np.float32)
    x = rng.random((1300, 1000, 3)).astype(np.float32)
    try:
        ir_gpu.set_enabled(False)
        t = time.time()
        cpu = R.guided_filter(g, [g, p], 8, 1e-3)
        t_cpu = time.time() - t
        box_cpu = R.box_mean(x, 15)
        ok, what = ir_gpu.available()
        if not ok:                                   # check the logic anyway, OpenCV's own fallback
            ir_gpu._STATE.update(ok=True, name="(no card: OpenCV fallback)")
            what = ir_gpu._STATE["name"]
        ir_gpu.set_enabled(True)
        R.guided_filter(g, [g, p], 8, 1e-3)          # first use compiles the card's programs
        t = time.time()
        gpu = R.guided_filter(g, [g, p], 8, 1e-3)
        t_gpu = time.time() - t
        assert ir_gpu.enabled(), "the card gave up: " + ir_gpu._STATE["error"]
        d = max(float(np.abs(a - b).max()) for a, b in zip(cpu, gpu))
        assert d < 1e-3, d
        assert np.abs(R.box_mean(x, 15) - box_cpu).max() < 1e-4
        nr = np.clip(rng.normal(30000, 900, (600, 800, 3)), 0, 65535).astype(np.uint16)
        a1 = H.denoise(nr, 1, 1)
        ir_gpu.set_enabled(False)
        assert np.array_equal(a1, H.denoise(nr, 1, 1)), "noise reduction should stay on the processor"
        return f"{what}: guided filter {t_cpu:.2f}s CPU, {t_gpu:.2f}s with the card, max difference {d:.1e}"
    finally:
        ir_gpu._STATE.clear()
        ir_gpu._STATE.update(keep)


@check("settings tab: graphics card choice is saved and applied (needs Qt)")
def _():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        raise _Skip("PySide6 not installed here")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import ir_gpu
    from unveil import core
    from unveil.app import MainWindow
    keep = dict(ir_gpu._STATE)
    before = core.load_state().get("use_gpu", False)
    w = MainWindow()
    try:
        st = w.settings_tab
        assert not hasattr(w.clean, "cores") and not hasattr(w.clean, "workers"), "core settings still shown"
        if not st.gpu_chk.isEnabled():
            return "no graphics card here: the option is greyed out"
        st.gpu_chk.setChecked(True)
        assert core.load_state().get("use_gpu") is True and ir_gpu._STATE["on"]
        st.gpu_chk.setChecked(False)
        assert core.load_state().get("use_gpu") is False and not ir_gpu.enabled()
        return "saved and applied both ways"
    finally:
        core.save_state({"use_gpu": before})
        ir_gpu._STATE.clear()
        ir_gpu._STATE.update(keep)
        w.server.close()
        w.deleteLater()
        app.processEvents()


@check("crash recorder: harmless Windows notices switch it off, real crashes are kept")
def _():
    import faulthandler
    from unveil import cleaner_logic as CL
    keep = dict(CL.APP_LOG)
    was_on = faulthandler.is_enabled()
    try:
        spam = "Windows fatal exception: code 0x8001010e\n\nThread 0x1 (most recent call first):\n  File x\n" * 6000
        f = TMP / "spam.crash.txt"
        f.write_text(spam)
        fh = open(f, "a")
        CL.APP_LOG.update(fault_fh=fh, fault_off=False)
        CL._check_crash_file()
        assert CL.APP_LOG.get("fault_off") and f.stat().st_size < 1000, f.stat().st_size
        g = TMP / "real.crash.txt"
        g.write_text(spam + "Windows fatal exception: access violation\n")
        CL.APP_LOG.update(fault_fh=open(g, "a"), fault_off=False)
        CL._check_crash_file()
        assert not CL.APP_LOG.get("fault_off") and g.stat().st_size > 100000
        CL.APP_LOG["fault_fh"].close()
    finally:
        CL.APP_LOG.clear()
        CL.APP_LOG.update(keep)
        if was_on and not faulthandler.is_enabled():
            faulthandler.enable()
    return "spam stopped, a real crash record left alone"


@check("blur check: old results get the upright-face mark; portrait raws are measured again")
def _():
    import ir_focus as F
    d = TMP / "upright"
    d.mkdir(exist_ok=True)
    land = d / "DSC_2001.JPG"
    cv2.imwrite(str(land), cv2.cvtColor(scene(600, 400, 21), cv2.COLOR_RGB2BGR))
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(scene(600, 400, 22), cv2.COLOR_RGB2BGR))
    port = d / "DSC_2002.NEF"                       # a raw file whose rotation tag says "turned"
    port.write_bytes(_tiff_blob([(0x010F, "ascii", "NIKON CORPORATION"), (0x0110, "ascii", "NIKON D90"),
                                 (0x0112, "short", 6)]) + jpg.tobytes())
    flat = d / "DSC_2003.NEF"
    flat.write_bytes(_tiff_blob([(0x010F, "ascii", "NIKON CORPORATION"), (0x0110, "ascii", "NIKON D90"),
                                 (0x0112, "short", 1)]) + jpg.tobytes())
    assert F.display_orientation(port) == 6 and F.display_orientation(flat) == 1
    svc = F.FocusService(d / "data")
    gone = d / "DSC_2004.JPG"
    for f in (land, port, flat, gone):
        svc.store.data[svc.store.key(f)] = {"src": str(f), "score": 50.0, "faces": [], "extras_version": 1,
                                            "face_model": "yunet", "camera": "NIKON D90", "name": f.name}
    calls = []
    real = F.extras
    F.extras = lambda f, g: (calls.append(Path(f).name), real(f, g))[1]
    try:
        m, r, missing = svc.upgrade_orientation()
    finally:
        F.extras = real
    has_faces = bool(F.face_detector()[1])
    assert missing == 1 and m + r == 3, (m, r, missing)
    if has_faces:
        assert calls == ["DSC_2002.NEF"] and r == 1, calls
    for f in (land, port, flat):
        assert svc.store.get(f).get("faces_upright"), f.name
    assert not svc.store.get(gone).get("faces_upright")
    again = svc.upgrade_orientation()                # nothing left to do the second time
    assert again[:2] == (0, 0), again
    saved = json.loads((d / "data" / "focus" / "results.json").read_text())
    assert sum(1 for v in saved.values() if v.get("faces_upright")) == 3
    return f"{m} marked, {r} portrait raw measured again, {missing} missing left alone"


@check("blur check: high-ISO grain isn't mistaken for detail; old grainy results re-checked")
def _():
    import ir_focus as F
    g = cv2.cvtColor(scene(1000, 664, 31), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    rng = np.random.default_rng(3)
    sharp = F.analyse(g)
    soft = F.analyse(cv2.GaussianBlur(g, (0, 0), 4))
    grainy_soft = F.analyse(np.clip(cv2.GaussianBlur(g, (0, 0), 4) + rng.normal(0, 0.012, g.shape)
                                    .astype(np.float32), 0, 1))
    grainy_sharp = F.analyse(np.clip(g + rng.normal(0, 0.012, g.shape).astype(np.float32), 0, 1))
    assert sharp["noise_aware"] and grainy_soft["noise"] > 2 * soft["noise"]
    assert grainy_soft["score"] <= soft["score"] + 15, (grainy_soft["score"], soft["score"])
    assert grainy_sharp["score"] >= sharp["score"] - 15, (grainy_sharp["score"], sharp["score"])
    d = TMP / "grain"
    d.mkdir(exist_ok=True)
    hi, lo, gone = d / "DSC_3001.JPG", d / "DSC_3002.JPG", d / "DSC_3003.JPG"
    for f in (hi, lo):
        cv2.imwrite(str(f), (g * 255).astype(np.uint8))
    svc = F.FocusService(d / "data")
    for f, iso in ((hi, 6400), (lo, 200), (gone, 3200)):
        svc.store.data[svc.store.key(f)] = {"src": str(f), "score": 99.0, "iso": iso, "decision": "keep",
                                            "camera": "NIKON D90", "name": f.name}
    m, r, missing = svc.upgrade_noise()
    assert (m, r, missing) == (1, 1, 1), (m, r, missing)
    assert svc.store.get(hi)["noise_aware"] and svc.store.get(hi)["decision"] == "keep"
    assert svc.store.get(lo)["score"] == 99.0 and svc.store.get(lo)["noise_aware"]
    assert svc.upgrade_noise()[:2] == (0, 0)
    return (f"blurred: {soft['score']:.0f} clean, {grainy_soft['score']:.0f} with grain; "
            f"sharp: {sharp['score']:.0f} clean, {grainy_sharp['score']:.0f} with grain")


@check("develop: every built-in look gives the same picture worked in bands (preview on several cores)")
def _():
    import ir_color as C
    w, h = 1200, 1100                    # tall enough for 4 bands of 256+ rows
    src = C.to_float(scene(w, h, 41))
    small = cv2.resize(src, (600, 550), interpolation=cv2.INTER_AREA)
    worst, name = 0.0, ""
    for pr in C.BUILTIN_PRESETS:
        p = C.merge_params(pr.get("params") or {})
        steps = C.build_steps(p, pr.get("steps") or [], 1.0)
        ctx = C.measure(steps, small, w, C.mask_context(p, w, h, None))
        c = dict(ctx, scale=1.0, full_width=w, origin=(0, 0))
        a = C.run_steps(src.copy(), steps, dict(c))
        b = C.run_steps_banded(src.copy(), steps, dict(c), workers=4)
        d = float(np.abs(a - b).max())
        if d > worst:
            worst, name = d, pr["name"]
    assert worst < 2e-3, (name, worst)
    return f"{len(C.BUILTIN_PRESETS)} looks, largest difference {worst:.1e} ({name[:40]})"


def _burst_scene(W, H, seed=0):
    """Fine-detail test scene at high resolution: bars, a frequency sweep, text, lights."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.full((H, W, 3), 0.15, np.float32)
    cx, cy = W * 0.25, H * 0.5
    r2 = (x - cx) ** 2 + (y - cy) ** 2
    zp = 0.5 + 0.5 * np.cos(r2 * np.pi / (W * 0.9))
    base = np.where((r2 < (W * 0.22) ** 2)[..., None], (0.1 + 0.6 * zp)[..., None], base)
    for i, p in enumerate((24, 16, 12, 9, 7)):
        x0 = int(W * 0.55) + i * int(W * 0.08)
        sl = (slice(int(H * 0.1), int(H * 0.45)), slice(x0, x0 + int(W * 0.06)))
        base[sl] = (0.1 + 0.7 * ((x[sl] // (p / 2)) % 2))[..., None] * np.array([1, 0.9, 0.7], np.float32)
    t8 = np.zeros((H, W), np.uint8)
    for i in range(5):
        cv2.putText(t8, "UNVEIL night 1234", (int(W * 0.5), int(H * (0.58 + 0.08 * i))), cv2.FONT_HERSHEY_SIMPLEX,
                    W / 2400 * (1 + 0.25 * i), 255, max(1, W // 800), cv2.LINE_AA)
    a = (t8.astype(np.float32) / 255)[..., None]
    base = base * (1 - a) + a * np.array([0.9, 0.85, 0.6], np.float32)
    for _ in range(30):
        cv2.circle(base, (int(rng.random() * W * 0.45 + W * 0.03), int(rng.random() * H * 0.25 + H * 0.72)),
                   int(rng.random() * W / 80 + 2), (rng.random(3) * 0.9).tolist(), -1, cv2.LINE_AA)
    return base


def _burst_render(truth, Hm, sw, sh, scale=1.0, OS=4, blur=0.5):
    """What a sensor of sw x sh (scaled) sees of `truth` (OS x finer) through Hm (ref -> frame)."""
    S_out = np.array([[1 / scale, 0, 0.5 / scale - 0.5], [0, 1 / scale, 0.5 / scale - 0.5], [0, 0, 1]])
    S_tr = np.array([[OS, 0, 0.5 * OS - 0.5], [0, OS, 0.5 * OS - 0.5], [0, 0, 1]])
    ss = max(1, int(round(OS / scale)))
    W_, H_ = int(round(sw * scale)) * ss, int(round(sh * scale)) * ss
    S_ss = np.array([[1 / ss, 0, 0.5 / ss - 0.5], [0, 1 / ss, 0.5 / ss - 0.5], [0, 0, 1]])
    M = S_tr @ np.linalg.inv(Hm) @ S_out @ S_ss
    img = cv2.warpPerspective(truth, M, (W_, H_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REFLECT)
    img = cv2.resize(img, (W_ // ss, H_ // ss), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(img, (0, 0), blur * scale)


def _burst(n, sw=480, sh=320, level=0.08, seed=1, mover=False):
    import ir_burst as IB
    rng = np.random.default_rng(seed)
    truth = _burst_scene(sw * 4, sh * 4, seed)
    frames, Hs = [], []
    for k in range(n):
        a = np.radians(rng.uniform(-0.3, 0.3)) if k else 0.0
        dx, dy = rng.uniform(-2.5, 2.5, 2) if k else (0.0, 0.0)
        c, s_ = np.cos(a), np.sin(a)
        cx, cy = sw / 2, sh / 2
        Hm = np.array([[c, -s_, cx - c * cx + s_ * cy + dx], [s_, c, cy - s_ * cx - c * cy + dy], [0, 0, 1]])
        img = _burst_render(truth, Hm, sw, sh)
        if mover and k:
            x0 = int(sw * 0.1 + k * 9)
            cv2.rectangle(img, (x0, int(sh * 0.1)), (x0 + 24, int(sh * 0.1) + 24), (0.9, 0.9, 0.9), -1)
        m = np.empty((sh, sw), np.float32)
        m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2] = (img[0::2, 0::2, 0], img[0::2, 1::2, 1],
                                                                      img[1::2, 0::2, 1], img[1::2, 1::2, 2])
        m *= level
        g = 7.5 / 4095
        e = rng.poisson(np.maximum(m, 0) / g) * g + rng.normal(0, 3.5 / 4095, m.shape)
        u16 = (np.clip(np.round(np.clip(e, 0, 1) * 4095) * 16, 0, 65535)).astype(np.uint16)
        frames.append(IB.Frame.from_mosaic(u16, "RGGB", f"f{k}"))
        Hs.append(Hm)
    return truth, frames, Hs


@check("night burst: frames lined up to a tenth of a pixel, noise falls with more shots, 2x adds real detail")
def _():
    import ir_burst as IB
    sw, sh, level = 480, 320, 0.08
    truth, frames, Hs = _burst(8, sw, sh, level)
    ref_t = IB._tone(frames[0].grey, frames[0].level)
    pts = np.array([[40, 40, 1], [sw - 40, 40, 1], [sw / 2, sh / 2, 1], [40, sh - 40, 1], [sw - 40, sh - 40, 1]]).T
    worst = 0.0
    for k in range(1, 8):
        Hh, cc = IB.align(ref_t, IB._tone(frames[k].grey, frames[k].level))
        assert Hh is not None, cc
        a = IB._to_full(Hh) @ pts
        b = Hs[k] @ pts
        worst = max(worst, float(np.abs(a[:2] / a[2] - b[:2] / b[2]).max()))
    assert worst < 0.2, worst

    def psnr(a, t, b):
        a, t = a[b:-b, b:-b], t[b:-b, b:-b]
        return 10 * np.log10(t.max() ** 2 / np.mean((a - t) ** 2))

    def run(fr, size):
        cam, notes = IB.merge_frames(fr, size, finish=False)
        ri = int(notes[0].split(": ")[1][1:])
        return cam, _burst_render(truth, Hs[ri], sw, sh, size) * level
    single = psnr(frames[0].demosaic(), _burst_render(truth, Hs[0], sw, sh) * level, 16)
    m2 = psnr(*run(frames[:2], 1.0), 16)
    m8 = psnr(*run(frames, 1.0), 16)
    assert m2 > single + 1.0 and m8 > m2 + 2.0, (single, m2, m8)
    cam2, t2 = run(frames, 2.0)
    m1, _ = IB.merge_frames(frames, 1.0, finish=False)
    up = cv2.resize(m1, (t2.shape[1], t2.shape[0]), interpolation=cv2.INTER_CUBIC)
    dz, enl = psnr(cam2, t2, 32), psnr(up, t2, 32)
    assert cam2.shape[:2] == (2 * sh, 2 * sw) and dz > enl + 0.2, (dz, enl)
    return (f"line-up within {worst:.2f} px; vs a clean scene: 1 shot {single:.1f} dB, 2 shots {m2:.1f}, "
            f"8 shots {m8:.1f}; 2x drizzle {dz:.1f} dB against {enl:.1f} for the same-size merge enlarged")


@check("night burst: moving things don't ghost, a shot of another scene is left out, a finished photo comes out")
def _():
    import ir_burst as IB
    sw, sh = 480, 320
    truth, frames, Hs = _burst(6, sw, sh, mover=True)
    band = (slice(int(sh * 0.08), int(sh * 0.1) + 30), slice(int(sw * 0.1), int(sw * 0.1) + 6 * 9 + 30))
    errs = {}
    for motion in (False, True):
        cam, notes = IB.merge_frames(frames, 1.0, motion=motion, finish=False)
        ri = int(notes[0].split(": ")[1][1:])
        errs[motion] = float(np.abs(cam[band] - frames[ri].demosaic()[band]).mean())
    assert errs[True] < 0.5 * errs[False], errs
    # a frame of something else entirely is left out, not merged
    other = IB.Frame.from_mosaic((np.random.default_rng(9).random((sh, sw)) * 3000).astype(np.uint16), "RGGB", "junk")

    class Info:                                    # colour fields of a typical camera (no matrix)
        camera_whitebalance = np.array([2.0, 1.0, 1.5, 1.0])
        daylight_whitebalance = np.array([2.0, 1.0, 1.5, 1.0])
        rgb_xyz_matrix = np.zeros((4, 3))

        class sizes:
            flip = 0
    for f in frames:
        f.info = Info()
    out, notes = IB.merge_frames(frames[:3] + [other], 1.5, noise="Light")
    assert any("junk: left out" in n for n in notes), notes
    assert out.dtype == np.uint16 and out.shape[2] == 3 and abs(out.shape[1] - 1.5 * sw + 30) <= 2, out.shape
    return f"ghosting {errs[False]:.4f} -> {errs[True]:.4f} away from the sharpest shot; finished {out.shape[1]}x{out.shape[0]}"


@check("noise: 'High quality' option (non-local means) is passed to cleaning and cleans better; big images in bands")
def _():
    import ir_hotpixel_fix as H
    from unveil import cleaner_logic as L
    s = dict(L.DEFAULTS, input="in", output="out", map="m.npz", noise="High quality (slower)")
    a = L.build_args(s)
    argv = a if isinstance(a, list) else None
    if argv is not None:
        assert "--nr-method" in argv and argv[argv.index("--nr-method") + 1] == "nlm", argv
    else:                                          # parsed options
        assert a.nr_method == "nlm", a
        assert L.build_args(dict(s, noise="Normal")).nr_method == "pyramid"
    clean = cv2.GaussianBlur(scene(400, 300, 5).astype(np.float32) / 255, (0, 0), 2.5)
    noisy = np.clip(clean + np.random.default_rng(1).normal(0, 0.05, clean.shape), 0, 1)
    u = (noisy * 65535).astype(np.uint16)

    def err(x):
        return float(np.sqrt(np.mean((x.astype(np.float32) / 65535 - clean) ** 2)))
    e0, e1, e2 = err(u), err(H.denoise(u, 1.0, 1.0)), err(H.denoise_hq(u, 1.0, 1.0))
    assert e2 < e0 * 0.85 and e2 < e1, (e0, e1, e2)
    tall = (np.random.default_rng(2).random((2000, 300, 3)) * 65535).astype(np.uint16)
    f = lambda z: cv2.GaussianBlur(z, (0, 0), 2)     # noqa: E731
    assert np.array_equal(H.in_bands(f, tall, rows=600), f(tall))
    return f"error {e0:.4f} -> {e1:.4f} (Normal) / {e2:.4f} (High quality)"


@check("hot-pixel engine: fingerprint and cleaning history")
def _():
    f = TMP / "fp.NEF"
    f.write_bytes(os.urandom(100000))
    assert H.fingerprint(f) == H.fingerprint(f)
    h = H.History(TMP / "hist")
    (TMP / "hist").mkdir(exist_ok=True)
    (TMP / "hist" / "fp_clean.dng").write_bytes(b"y")
    h.record(f, TMP / "hist" / "fp_clean.dng")
    assert h.is_done(f, ".dng") and [p.name for p in H.History(TMP / "hist").outputs_of(f)] == ["fp_clean.dng"]


def main():
    lines = [f"Unveil self-test {time.strftime('%Y-%m-%d %H:%M:%S')}  (Python {sys.version.split()[0]}, "
             f"numpy {np.__version__}, OpenCV {cv2.__version__})", ""]
    for status, name, note in RESULTS:
        first, *rest = note.split("\n")
        lines.append(f"{status}  {name}  {first}")
        if status == "FAIL":
            lines += ["      " + r for r in rest if r.strip()][-12:]
    n_fail = sum(1 for r in RESULTS if r[0] == "FAIL")
    n_pass = sum(1 for r in RESULTS if r[0] == "PASS")
    lines += ["", f"{n_pass} passed, {n_fail} failed, {len(RESULTS) - n_pass - n_fail} skipped"]
    text = "\n".join(lines)
    print(text)
    try:
        (HERE / "last_results.txt").write_text(text, encoding="utf-8")
    except OSError:
        pass
    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
