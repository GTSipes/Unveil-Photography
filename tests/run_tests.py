"""Unveil self-test: checks the engines and Unveil's own logic on made-up test
images in a temporary folder. Your photos, settings and models are never touched
(Unveil's data folder is redirected to the temporary folder while it runs).

    python tests/run_tests.py            (or double-click Run_tests.bat)
    python tests/run_tests.py --raw PHOTO.NEF   also develop one RAW with Darktable (read only)

Writes tests/last_results.txt. Exit code 0 = everything passed.
"""
from __future__ import annotations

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
