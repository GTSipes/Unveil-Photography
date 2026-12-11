"""Library logic (no GUI): filter tags, star ratings and colour labels in XMP
sidecars Darktable also reads, each photo's status, and SD-card import.

Original photos are only ever read. Ratings and labels go into a sidecar next
to the photo named the way Darktable names them ("DSC_0001.NEF.xmp"); an
existing sidecar keeps everything else in it (Darktable's edit history etc.).
Filter tags are Unveil's own, kept in the data folder (library.json).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from . import core
from .core import F, H

# filter tag -> (label, RAW white balance choice in Clean/Develop, look family)
FILTERS = {
    "": ("Not tagged", None, None),
    "none": ("No filter (visible light)", "As shot (camera)", "any"),
    "vis": ("Visible bandpass / hot mirror", "As shot (camera)", "any"),
    # 550nm: no D90 white balance measured yet; the 590nm one is the nearest (both orange long-pass)
    "550": ("Kolari 550nm / Tiffen Orange 21", "LifePixel Super Color 590nm", "550"),
    "590": ("Super Color 590nm", "LifePixel Super Color 590nm", "590"),
    "665": ("665nm", "As shot (camera)", "665"),
    "720": ("Hoya R72 / 720nm", "Hoya R72 infrared", "720"),
    "full": ("Full spectrum (no filter)", "As shot (camera)", "full"),
    "uv": ("UV bandpass", "As shot (camera)", "uv"),
    "irchrome": ("Kolari IR Chrome", "As shot (camera)", "irchrome"),
    "candy": ("Kolari Candy Chrome", "As shot (camera)", "candy"),
    "blueir": ("Blue + IR (NDVI, Super Blue)", "As shot (camera)", "blueir"),
    "redir": ("Red + IR dual-band (NDVI)", "As shot (camera)", "redir"),
    "ha": ("H-alpha narrowband (night sky)", "As shot (camera)", "ha"),
    "dual": ("Dual-band H-alpha + OIII (night sky)", "As shot (camera)", "dual"),
}
LABELS = ["red", "yellow", "green", "blue", "purple"]          # Darktable's colour label order
LABEL_COLORS = {"red": "#e5534b", "yellow": "#d6c24a", "green": "#57ab5a", "blue": "#539bf5", "purple": "#b083f0"}
PHOTO_EXTS = set(core.PHOTO_EXTS)


def _key(path):
    """RAW and JPEG shot together share one key (same folder and name)."""
    p = Path(path)
    return f"{str(p.parent).lower()}|{p.stem.lower()}"


# ================================================================ filter tags
class TagStore:
    def __init__(self, path=None):
        self.path = Path(path or core.data_dir() / "library.json")
        self.lock = threading.Lock()
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            d = {}
        self.tags = dict(d.get("tags", {}))

    def get(self, path):
        return self.tags.get(_key(path), "")

    def set(self, paths, tag):
        with self.lock:
            for p in paths:
                if tag:
                    self.tags[_key(p)] = tag
                else:
                    self.tags.pop(_key(p), None)
            self._save()

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"tags": self.tags}, indent=0), encoding="utf-8")
        tmp.replace(self.path)


_TAGS = None


def tags():
    global _TAGS
    if _TAGS is None:
        _TAGS = TagStore()
    return _TAGS


def raw_wb_for(path, default=None):
    """The RAW white balance name for a photo's filter tag (None if untagged)."""
    t = tags().get(path)
    return FILTERS.get(t, ("", None, None))[1] or default


# ================================================================ sidecars
def sidecar(path):
    return Path(str(path) + ".xmp")


_RATING = re.compile(r'xmp:Rating\s*=\s*"(-?\d+)"|<xmp:Rating>(-?\d+)</xmp:Rating>')
_LABELS = re.compile(r"<darktable:colorlabels>.*?</darktable:colorlabels>", re.S)


def read_sidecar(path):
    """(rating 0-5 or -1 rejected, [labels]) from the photo's XMP sidecar."""
    try:
        t = sidecar(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, []
    m = _RATING.search(t)
    rating = int(m.group(1) or m.group(2)) if m else 0
    labs = []
    m = _LABELS.search(t)
    if m:
        for n in re.findall(r"<rdf:li>(\d)</rdf:li>", m.group(0)):
            if int(n) < len(LABELS):
                labs.append(LABELS[int(n)])
    return rating, labs


def _labels_xml(labels):
    lis = "".join(f"<rdf:li>{LABELS.index(x)}</rdf:li>" for x in labels if x in LABELS)
    return f"<darktable:colorlabels><rdf:Seq>{lis}</rdf:Seq></darktable:colorlabels>"


def write_sidecar(path, rating=None, labels=None):
    """Set the rating and/or colour labels, keeping the rest of an existing sidecar."""
    sc = sidecar(path)
    if sc.exists():
        t = sc.read_text(encoding="utf-8", errors="replace")
        if rating is not None:
            if _RATING.search(t):
                t = _RATING.sub(lambda m: f'xmp:Rating="{rating}"' if m.group(1) is not None
                                else f"<xmp:Rating>{rating}</xmp:Rating>", t, count=1)
            else:
                t = t.replace("<rdf:Description ", f'<rdf:Description xmp:Rating="{rating}" ', 1)
                if 'xmlns:xmp="' not in t:
                    t = t.replace("<rdf:Description ", '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" ', 1)
        if labels is not None:
            new = _labels_xml(labels)
            if _LABELS.search(t):
                t = _LABELS.sub(new, t, count=1)
            elif "</rdf:Description>" in t:
                t = t.replace("</rdf:Description>", f"   {new}\n  </rdf:Description>", 1)
            elif "/>" in t.split("<rdf:Description", 1)[-1]:
                # self-closed Description: open it so the labels can go inside
                head, tail = t.split("<rdf:Description", 1)
                tail = tail.replace("/>", f">\n   {new}\n  </rdf:Description>", 1)
                t = head + "<rdf:Description" + tail
            if 'xmlns:darktable="' not in t:
                t = t.replace("<rdf:Description ", '<rdf:Description xmlns:darktable="http://darktable.sf.net/" ', 1)
    else:
        r0, l0 = (0, [])
        rating = r0 if rating is None else rating
        labels = l0 if labels is None else labels
        t = f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:darktable="http://darktable.sf.net/"
   xmp:Rating="{rating}"
   xmpMM:DerivedFrom="{Path(path).name}">
   {_labels_xml(labels)}
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""
    tmp = sc.with_name(sc.name + ".tmp")
    tmp.write_text(t, encoding="utf-8")
    tmp.replace(sc)


# ================================================================ status
_FP = {}            # (path, size, mtime) -> fingerprint, for this session


def fingerprint(f):
    """The cleaner's identity of a photo (size + first 64 KB), cached."""
    try:
        st = os.stat(f)
    except OSError:
        return None
    k = (str(f), st.st_size, int(st.st_mtime))
    if k not in _FP:
        try:
            _FP[k] = H.fingerprint(f)
        except OSError:
            _FP[k] = None
    return _FP[k]


def cleaned_index(folder, output_root):
    """{fingerprint: [cleaned copies that still exist]} from the cleaning history in
    the output folder (and its sub-folder named like `folder`). Matching by content,
    not name: the camera reuses names (DSC_0001) in every folder."""
    out = {}
    if not output_root:
        return out
    root = Path(output_root)
    for od in (root / Path(folder).name, root):
        if not (od / H.HISTORY_NAME).is_file():
            continue
        try:
            hist = H.History(od)
        except Exception:
            continue
        for (fp, _suffix), e in hist.entries.items():
            if hist.owner.get(e["output"]) != fp:
                continue                               # a same-named photo wrote over it since
            p = od / e["output"]
            if p.is_file():
                lst = out.setdefault(fp, [])
                if p not in lst:
                    lst.append(p)
    return out


def cleaned_outputs_of(f, index):
    fp = fingerprint(f)
    return list(index.get(fp, [])) if fp else []


def list_photos(folder):
    try:
        return sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in PHOTO_EXTS),
                      key=lambda p: p.name.lower())
    except OSError:
        return []


def list_media(folder):
    """Photos and videos in a folder (the Library shows both)."""
    try:
        return sorted((p for p in Path(folder).iterdir()
                       if p.is_file() and p.suffix.lower() in PHOTO_EXTS | H.VIDEO_EXTS),
                      key=lambda p: p.name.lower())
    except OSError:
        return []


def pair_up(files):
    """[(main file, twin or None)]: a RAW with its same-named JPEG is one photo."""
    by = {}
    for f in files:
        by.setdefault(f.stem.lower(), []).append(f)
    out = []
    for f in files:
        grp = by[f.stem.lower()]
        raws = [g for g in grp if g.suffix.lower() in F.RAW_EXT]
        jpgs = [g for g in grp if g.suffix.lower() in F.JPEG_EXT]
        if raws and jpgs and len(grp) == 2:
            if f is raws[0]:
                out.append((f, jpgs[0]))
            continue                                       # the JPEG twin goes with its RAW
        out.append((f, None))
    return out


# ================================================================ SD-card import
def card_folders():
    """Camera folders on memory cards: DCIM folders on any drive (Windows) or under
    /run/media and /media (Linux)."""
    roots = []
    if os.name == "nt":
        import ctypes
        import string
        k32 = ctypes.windll.kernel32
        mask = k32.GetLogicalDrives()
        for i, d in enumerate(string.ascii_uppercase):
            if i < 2 or not mask & (1 << i):
                continue
            if k32.GetDriveTypeW(f"{d}:\\") not in (2, 3):     # removable or local disk only (no network drives)
                continue
            p = Path(f"{d}:/DCIM")
            try:
                if p.is_dir():
                    roots.append(p)
            except OSError:
                continue
    else:
        for base in (Path("/run/media"), Path("/media")):
            try:
                roots += [p for p in base.glob("*/*/DCIM") if p.is_dir()] + [p for p in base.glob("*/DCIM") if p.is_dir()]
            except OSError:
                continue
    out = []
    for r in roots:
        try:
            out += sorted(p for p in r.iterdir() if p.is_dir())
        except OSError:
            continue
    return out


def quick_id(f):
    """Size + hash of the first 64 KB (the same as the cleaner's fingerprint)."""
    return H.fingerprint(f)


def plan_import(sources, dest_root, index_cache=None, progress=None):
    """What an import would copy: [(src, dst)] plus skipped duplicates. A photo is a
    duplicate when one with the same size and first 64 KB already sits anywhere
    under dest_root (whatever its name), or the same name and size is in its target."""
    dest_root = Path(dest_root)
    have = index_cache if index_cache is not None else {}
    if not have:
        for p in dest_root.rglob("*"):
            if p.is_file() and p.suffix.lower() in PHOTO_EXTS | H.VIDEO_EXTS:
                have.setdefault(p.stat().st_size, []).append(p)
    todo, dup = [], []
    files = []
    for folder in sources:
        files += [(Path(folder), f) for f in sorted(Path(folder).iterdir())
                  if f.is_file() and f.suffix.lower() in PHOTO_EXTS | H.VIDEO_EXTS]
    for i, (folder, f) in enumerate(files):
        if progress:
            progress(i, len(files), f.name)
        dst = dest_root / folder.name / f.name
        size = f.stat().st_size
        same = have.get(size, [])
        if dst.exists() and dst.stat().st_size == size:
            dup.append((f, dst))
            continue
        if same:
            fid = quick_id(f)
            match = next((s for s in same if quick_id(s) == fid), None)
            if match:
                dup.append((f, match))
                continue
        if dst.exists():                                    # same name, different photo: keep both
            k = 1
            while (dst.with_name(f"{dst.stem}_{k}{dst.suffix}")).exists():
                k += 1
            dst = dst.with_name(f"{dst.stem}_{k}{dst.suffix}")
        todo.append((f, dst))
    return todo, dup


def copy_files(pairs, progress=None, stop=None):
    """Copy (never move) with size check. Returns [copied destinations]."""
    done = []
    for i, (src, dst) in enumerate(pairs):
        if stop is not None and stop.is_set():
            break
        if progress:
            progress(i, len(pairs), src.name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        shutil.copy2(src, tmp)
        if tmp.stat().st_size != src.stat().st_size:
            tmp.unlink()
            raise IOError(f"copy of {src.name} came out the wrong size")
        tmp.replace(dst)
        done.append(dst)
    return done


def folder_hash(folder):
    return hashlib.md5(str(folder).lower().encode()).hexdigest()[:10]


def now():
    return time.strftime("%Y-%m-%d %H:%M")
