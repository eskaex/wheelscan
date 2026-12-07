"""
Langkah 1: siapkan data.

Dataset 1 (latih/validasi/uji): nirmalendu01/vehicle_dataset (subset "images")
  Foto jalanan COCO dengan kotak kendaraan. Tiap kotak dipotong jadi satu foto
  dengan satu label, lalu diubah ke 128x128.
  Pembagian 70/15/15 berdasarkan cocoid (satu foto asal tidak pernah terbelah
  ke dua split, jadi tidak ada kebocoran data).

Dataset 2: aryadytm/vehicle-classification-512x512
  Hanya kelas yang cocok dengan 8 kelas kita yang dipakai. Dibagi bertingkat per kelas:
  40% latih, 10% validasi, 50% uji (holdout yang tidak pernah dilihat saat latih).
  Alasannya: Dataset 1 hanya berisi potongan foto jalanan, sehingga model gagal pada foto
  satu kendaraan dengan latar bersih (foto katalog). Sebagian Dataset 2 ikut dilatih supaya
  model melihat kedua jenis foto.

Hasil:
  data/images/d1/{train,val,test}/<kelas>/*.jpg
  data/images/d2/img/<kelas>/*.jpg
  data/manifest.csv   (path, label, split, dataset, source_id, orig_w, orig_h)
  data/dataset_stats.json  struktur anotasi Dataset 1 (kotak per foto, ukuran kotak, alasan kotak
                           dibuang) dan pemetaan kelas Dataset 2 (dipakai/dibuang), untuk EDA dan laporan

Kalau foto Dataset 1 sudah ada di data/images/d1 (dari jalankan sebelumnya),
foto itu dipakai ulang dan Dataset 1 tidak diunduh lagi. Pakai --redo-d1 untuk mengulang.

Contoh:
  python prepare_data.py                    # default: maks 2500 potongan per kelas
  python prepare_data.py --max-per-class 800   # versi cepat untuk uji coba
  python prepare_data.py --redo-d1          # paksa ulang Dataset 1
"""
import argparse
import csv
import random
import json
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from datasets import load_dataset
from PIL import Image

from features import CLASSES, preprocess

D1_NAME = "nirmalendu01/vehicle_dataset"
D2_NAME = "aryadytm/vehicle-classification-512x512"

# Nama kelas Dataset 2 -> kelas kita (huruf besar/kecil diabaikan).
# Kelas lain (Ambulance, Van, Helicopter, dll.) dibuang dan dilaporkan.
D2_MAP = {"bicycle": "bicycle", "boat": "boat", "bus": "bus", "car": "car",
          "motorcycle": "motorcycle", "truck": "truck", "taxi": "car",
          "motorbike": "motorcycle", "ship": "boat", "airplane": "airplane",
          "aeroplane": "airplane", "plane": "airplane", "train": "train"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
D1_DONE = "_selesai.json"
D1_META = "_meta.csv"
D1_STATS = "_stats.json"
SIZE_EDGES = [0, 24, 48, 64, 96, 128, 192, 256, 512]
HEADER = ["path", "label", "split", "dataset", "source_id", "orig_w", "orig_h"]


def split_of(cocoid):
    r = cocoid % 20
    return "train" if r < 14 else ("val" if r < 17 else "test")


def save(img_u8, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_u8).save(path, quality=95)


def size_bin(side):
    for lo, hi in zip(SIZE_EDGES, SIZE_EDGES[1:]):
        if side < hi:
            return f"{lo}-{hi - 1}"
    return f">={SIZE_EDGES[-1]}"


def prepare_d1(out, rows, max_per_class, min_side, max_per_image, pad):
    counts = Counter()
    seen = 0
    # statistik anotasi (rencana EDA "struktur anotasi" di proposal)
    boxes_per_photo = Counter()     # jumlah kotak kendaraan dalam satu foto
    boxes_seen = Counter()          # semua kotak per kelas yang terbaca
    dropped = defaultdict(Counter)  # alasan kotak dibuang -> per kelas
    side_hist = Counter()           # sisi terpendek semua kotak yang terbaca
    example = None
    retries = 0
    t0 = time.time()
    while True:
        try:
            ds = load_dataset(D1_NAME, "images", split="train", streaming=True)
            if seen:
                ds = ds.skip(seen)
            for ex in ds:
                seen += 1
                if all(counts[c] >= max_per_class for c in CLASSES):
                    break
                img = ex["image"].convert("RGB")
                W, H = img.size
                if example is None:
                    example = {"kolom": sorted(k for k in ex if k != "image"), "ukuran_foto": [W, H],
                               "contoh_kotak_xywh": [list(map(float, b)) for b in ex["vehicle_bboxes_xywh"][:2]],
                               "contoh_label": list(ex["vehicle_bbox_labels"][:2])}
                boxes_per_photo[len(ex["vehicle_bbox_labels"])] += 1
                per_img = Counter()
                for (x, y, w, h), lab in zip(ex["vehicle_bboxes_xywh"], ex["vehicle_bbox_labels"]):
                    boxes_seen[lab] += 1
                    side_hist[size_bin(min(w, h))] += 1
                    # urutan pemeriksaan hanya menentukan alasan yang dicatat, bukan kotak yang dipakai
                    if lab not in CLASSES:
                        dropped["label di luar 8 kelas"][lab] += 1
                        continue
                    if w < min_side or h < min_side:
                        dropped[f"terlalu kecil (sisi < {min_side} px)"][lab] += 1
                        continue
                    if counts[lab] >= max_per_class:
                        dropped[f"kuota kelas penuh ({max_per_class})"][lab] += 1
                        continue
                    if per_img[lab] >= max_per_image:
                        dropped[f"maks. {max_per_image} per kelas per foto"][lab] += 1
                        continue
                    px, py = w * pad, h * pad
                    box = (max(0, int(x - px)), max(0, int(y - py)),
                           min(W, int(x + w + px)), min(H, int(y + h + py)))
                    crop = preprocess(img.crop(box))
                    sp = split_of(int(ex["cocoid"]))
                    k = per_img[lab]
                    p = out / "d1" / sp / lab / f"{ex['cocoid']}_{k}.jpg"
                    save(crop, p)
                    rows.append([str(p), lab, sp, "d1", ex["cocoid"], int(w), int(h)])
                    counts[lab] += 1
                    per_img[lab] += 1
                if seen % 500 == 0:
                    el = time.time() - t0
                    print(f"  {seen} foto dibaca ({el/60:.1f} menit) | " +
                          ", ".join(f"{c}:{counts[c]}" for c in CLASSES), flush=True)
            break
        except Exception as e:  # koneksi putus saat streaming -> lanjut dari posisi terakhir
            retries += 1
            if retries > 5:
                raise
            print(f"  koneksi bermasalah ({e!r}), coba lagi dari foto ke-{seen}...")
            time.sleep(10)
    (out / "d1").mkdir(parents=True, exist_ok=True)
    with open(out / "d1" / D1_META, "w", newline="") as f:
        csv.writer(f).writerows([HEADER] + rows)
    (out / "d1" / D1_DONE).write_text(json.dumps(dict(counts)))
    bins = [size_bin(e) for e in SIZE_EDGES[:-1]] + [f">={SIZE_EDGES[-1]}"]
    stats = {"foto_dibaca": int(sum(boxes_per_photo.values())), "kotak_dibaca": int(sum(boxes_seen.values())),
             "kotak_dipakai": int(sum(counts.values())),
             "kotak_per_kelas_dibaca": dict(boxes_seen), "kotak_per_kelas_dipakai": dict(counts),
             "kotak_dibuang": {r: dict(c) for r, c in dropped.items()},
             "kotak_per_foto": {str(k): v for k, v in sorted(boxes_per_photo.items())},
             "sisi_terpendek_kotak": {b: side_hist[b] for b in bins},
             "format_anotasi": example,
             "pengaturan": {"min_side": min_side, "max_per_image": max_per_image,
                            "max_per_class": max_per_class, "pad": pad}}
    (out / "d1" / D1_STATS).write_text(json.dumps(stats, indent=2))
    print("Dataset 1 selesai:", dict(counts))


def d1_rows_from_disk(out):
    """Baca ulang foto Dataset 1 yang sudah tersimpan (nama file: <cocoid>_<k>.jpg)."""
    meta = {}
    if (out / "d1" / D1_META).exists():
        with open(out / "d1" / D1_META) as f:
            for r in list(csv.reader(f))[1:]:
                meta[r[0]] = r[5:7]
    rows = []
    for sp in ("train", "val", "test"):
        for lab in CLASSES:
            for p in sorted((out / "d1" / sp / lab).glob("*.jpg")):
                rows.append([str(p), lab, sp, "d1", p.stem.split("_")[0]] + meta.get(str(p), ["", ""]))
    return rows


def _d2_add(out, rows, counts, img, lab, key):
    p = out / "d2" / "img" / lab / f"{key}.jpg"
    w, h = img.size
    save(preprocess(img), p)
    rows.append([str(p), lab, "", "d2", key, w, h])
    counts[lab] += 1


def assign_d2_splits(rows, frac_train, frac_val, seed=42):
    """Bagi Dataset 2 bertingkat per kelas: latih / validasi / uji."""
    by_lab = defaultdict(list)
    for r in rows:
        by_lab[r[1]].append(r)
    rng = random.Random(seed)
    for lab, rs in by_lab.items():
        rs.sort(key=lambda r: r[4])
        rng.shuffle(rs)
        n_tr, n_va = int(round(len(rs) * frac_train)), int(round(len(rs) * frac_val))
        for i, r in enumerate(rs):
            r[2] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")


def d2_from_parquet(out, rows, counts, dropped, orig):
    """Versi parquet yang dibuat Hugging Face untuk viewer (label sudah terbaca rapi)."""
    dd = load_dataset(D2_NAME, revision="refs/convert/parquet",
                      data_files={"train": "default/train/*.parquet",
                                  "validation": "default/validation/*.parquet"})
    for split_name, ds in dd.items():
        names = getattr(ds.features["label"], "names", None)
        if not names:
            raise ValueError("kolom label tidak punya nama kelas")
        for i, ex in enumerate(ds):
            name = names[ex["label"]]
            orig[split_name][name] += 1
            lab = D2_MAP.get(name.strip().lower())
            if lab is None:
                dropped[name] += 1
                continue
            _d2_add(out, rows, counts, ex["image"], lab, f"{split_name}_{i}")


def d2_from_zip(out, rows, counts, dropped, orig):
    """Cadangan: unduh zip asli dan ambil label dari nama folder tiap foto."""
    from huggingface_hub import hf_hub_download
    for split_name in ("train", "validation"):
        path = hf_hub_download(D2_NAME, f"data/{split_name}.zip", repo_type="dataset")
        with zipfile.ZipFile(path) as zf:
            for i, info in enumerate(zf.infolist()):
                parts = PurePosixPath(info.filename).parts
                if (info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in IMG_EXT
                        or any(x.startswith("__MACOSX") or x.startswith(".") for x in parts)):
                    continue
                # label = folder tepat di atas file (bukan folder di atasnya, karena
                # nama folder split "train" bisa tertukar dengan kelas kereta/train)
                parent = parts[-2] if len(parts) >= 2 else "(tanpa folder)"
                orig[split_name][parent] += 1
                lab = D2_MAP.get(parent.strip().lower())
                if lab is None:
                    dropped[parent] += 1
                    continue
                with zf.open(info) as fh:
                    img = Image.open(fh)
                    img.load()
                _d2_add(out, rows, counts, img, lab, f"{split_name}_{i}")


def prepare_d2(out, rows, frac_train=0.4, frac_val=0.1):
    """Mengembalikan True kalau berhasil. Gagal tidak menghentikan proses (uji eksternal dilewati)."""
    for name, fn in (("parquet", d2_from_parquet), ("zip", d2_from_zip)):
        shutil.rmtree(out / "d2", ignore_errors=True)
        new_rows, counts, dropped, orig = [], Counter(), Counter(), defaultdict(Counter)
        try:
            print(f"  mencoba memuat versi {name}...")
            fn(out, new_rows, counts, dropped, orig)
            if not new_rows:
                raise ValueError("tidak ada foto yang cocok dengan 8 kelas")
        except Exception as e:
            print(f"  versi {name} gagal: {e!r}")
            continue
        assign_d2_splits(new_rows, frac_train, frac_val)
        rows.extend(new_rows)
        total = Counter()
        for c in orig.values():
            total.update(c)
        stats = {"sumber": name, "foto_asli": int(sum(total.values())), "kelas_asli": len(total),
                 "foto_per_split_asli": {k: int(sum(v.values())) for k, v in orig.items()},
                 "kelas": {k: {"jumlah": int(v), "menjadi": D2_MAP.get(k.strip().lower())}
                           for k, v in sorted(total.items())},
                 "foto_dipakai": len(new_rows), "dipakai_per_kelas": dict(counts),
                 "pembagian": {"latih": frac_train, "validasi": frac_val,
                               "uji": round(1 - frac_train - frac_val, 2)}}
        (out / "d2" / "_stats.json").write_text(json.dumps(stats, indent=2))
        print("Dataset 2 dipakai:", dict(counts))
        print("Dataset 2 dibuang (kelas di luar 8 jenis):", dict(dropped))
        return True
    shutil.rmtree(out / "d2", ignore_errors=True)
    print("\n*** PERINGATAN: Dataset 2 gagal dimuat. Training tetap bisa jalan, tapi tanpa uji "
          "eksternal. Jalankan prepare_data.py lagi nanti untuk mencoba ulang Dataset 2 saja. ***\n")
    return False


def write_stats(out):
    """Gabungkan statistik D1 dan D2 ke data/dataset_stats.json (dibaca eda.py dan make_report.py)."""
    stats = {}
    for key, p in (("d1", out / "d1" / D1_STATS), ("d2", out / "d2" / "_stats.json")):
        if p.exists():
            stats[key] = json.loads(p.read_text())
    Path("data").mkdir(exist_ok=True)
    Path("data/dataset_stats.json").write_text(json.dumps(stats, indent=2))


def write_manifest(rows):
    Path("data").mkdir(exist_ok=True)
    with open("data/manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/images")
    ap.add_argument("--max-per-class", type=int, default=2500)
    ap.add_argument("--min-side", type=int, default=48, help="kotak lebih kecil dari ini (piksel) dibuang")
    ap.add_argument("--max-per-image", type=int, default=2, help="maks potongan per kelas per foto")
    ap.add_argument("--pad", type=float, default=0.08, help="tambahan tepi kotak (proporsi)")
    ap.add_argument("--skip-d2", action="store_true")
    ap.add_argument("--d2-train", type=float, default=0.4, help="porsi Dataset 2 untuk latih (0 = uji saja)")
    ap.add_argument("--d2-val", type=float, default=0.1, help="porsi Dataset 2 untuk validasi")
    ap.add_argument("--redo-d1", action="store_true", help="unduh ulang Dataset 1 walau fotonya sudah ada")
    a = ap.parse_args()

    out = Path(a.out)
    rows = d1_rows_from_disk(out) if not a.redo_d1 else []
    have_splits = {r[2] for r in rows}
    if rows and have_splits == {"train", "val", "test"}:
        print(f"Memakai {len(rows)} foto Dataset 1 yang sudah ada di {out / 'd1'} "
              "(pakai --redo-d1 untuk mengunduh ulang).")
        if not (out / "d1" / D1_DONE).exists():
            print("  Catatan: tanda selesai tidak ditemukan. Cek jumlah per kelas di ringkasan; "
                  "kalau jauh lebih sedikit dari biasanya, jalankan ulang dengan --redo-d1.")
    else:
        rows = []
        shutil.rmtree(out / "d1", ignore_errors=True)
        print("Menyiapkan Dataset 1 (streaming, bisa 10-30 menit)...")
        prepare_d1(out, rows, a.max_per_class, a.min_side, a.max_per_image, a.pad)
    write_manifest(rows)  # simpan dulu, supaya hasil Dataset 1 aman kalau Dataset 2 gagal

    if not a.skip_d2:
        print("Menyiapkan Dataset 2...")
        prepare_d2(out, rows, a.d2_train, a.d2_val)
        write_manifest(rows)
    write_stats(out)

    table = defaultdict(Counter)
    for _, lab, sp, d, *_ in rows:
        table[f"{d}/{sp}"][lab] += 1
    print("\nRingkasan jumlah foto:")
    for k in sorted(table):
        print(f"  {k:10s}", dict(table[k]), "total", sum(table[k].values()))
    print("Tersimpan: data/manifest.csv")


if __name__ == "__main__":
    main()
