import json
import sys
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import pandas as pd

from features import CLASSES, N_FEATURES

RESULTS = Path("results")
MODELS = Path("models")
DEPLOY = Path("deploy")
GITHUB_LIMIT_MB = 100   
PART_MB = 45            
ORDER = ["SVM", "kNN", "Naive Bayes", "CNN"]
FILES = {"SVM": "svm.joblib", "kNN": "knn.joblib", "Naive Bayes": "nb.joblib", "CNN": "cnn.pt"}


def pkg(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def split_file(path, part_mb=PART_MB):
    data = path.read_bytes()
    size = int(part_mb * 1e6)
    if len(data) <= size:
        return
    for i in range(0, len(data), size):
        path.with_name(f"{path.name}.part{i // size:02d}").write_bytes(data[i:i + size])
    path.unlink()


def main():
    results = {}
    for f in RESULTS.glob("*.json"):
        r = json.loads(f.read_text())
        if "model" in r:
            results[r["model"]] = r
    if not results:
        raise SystemExit("Belum ada hasil. Jalankan train_classic.py dan train_cnn.py dulu.")

    rows = []
    for m in [m for m in ORDER if m in results]:
        r = results[m]
        row = {"Model": m,
               "Val acc": r["val"]["accuracy"], "Val macro-F1": r["val"]["macro_f1"],
               "Test acc": r["test"]["accuracy"], "Test macro-F1": r["test"]["macro_f1"]}
        if "d2" in r:
            row["Dataset 2 acc"] = r["d2"]["accuracy"]
            row["Dataset 2 macro-F1"] = r["d2"]["macro_f1"]
        row["Waktu latih (dtk)"] = r["train_time_s"]
        row["Waktu prediksi (ms/foto)"] = r.get("predict_ms_per_image")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "perbandingan_model.csv", index=False)
    try:
        (RESULTS / "perbandingan_model.md").write_text(df.to_markdown(index=False))
    except ImportError:
        pass
    print(df.to_string(index=False))

    klasik = [r for r in results.values() if r["model"] != "CNN"]
    if not klasik:
        raise SystemExit("Belum ada model klasik. Jalankan train_classic.py dulu.")
    best = max(klasik, key=lambda r: r["val"]["macro_f1"])["model"]
    print(f"\nModel aplikasi (model klasik dengan macro-F1 validasi tertinggi): {best}")
    if "CNN" in results:
        print("CNN hanya pembanding (sesuai proposal); tebakannya tetap tampil di tabel perbandingan aplikasi.")

    meta = {
        "best_model": best,
        "selection_rule": "model klasik dengan macro-F1 validasi tertinggi; CNN hanya pembanding",
        "classes": CLASSES,
        "n_features": N_FEATURES,
        "models": {m: FILES[m] for m in ORDER if m in results and (MODELS / FILES[m]).exists()},
        "metrics": {m: {"val_macro_f1": results[m]["val"]["macro_f1"],
                        "test_macro_f1": results[m]["test"]["macro_f1"]} for m in results},
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))

    # folder deploy (Streamlit Community Cloud)
    if DEPLOY.exists():
        shutil.rmtree(DEPLOY)
    (DEPLOY / "models").mkdir(parents=True)
    for f in ["app.py", "features.py", "cnn_infer.py"]:
        shutil.copy(f, DEPLOY / f)
    app_files = {}
    for m, f in meta["models"].items():
        if m == "CNN":
            from cnn import export_numpy
            export_numpy(MODELS / f, DEPLOY / "models" / "cnn.npz")
            app_files[m] = "cnn.npz"
        else: 
            joblib.dump(joblib.load(MODELS / f), DEPLOY / "models" / f, compress=3)
            split_file(DEPLOY / "models" / f)
            app_files[m] = f
    (DEPLOY / "models" / "meta.json").write_text(json.dumps({**meta, "models": app_files}, indent=2))

    req = []
    for name in ["numpy", "pandas", "scikit-learn", "scikit-image", "joblib", "pillow", "streamlit"]:
        v = pkg(name)
        req.append(f"{name}=={v}" if v else name)
    (DEPLOY / "requirements.txt").write_text("\n".join(req) + "\n")

    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    (DEPLOY / "README.md").write_text("\n".join([
        "# WheelScan", "",
        "Unggah foto kendaraan, aplikasi menebak jenisnya "
        "(mobil, motor, bus, truk, sepeda, kereta, kapal, pesawat).", "",
        f"Model deployment: **{best}**. Data: nirmalendu01/vehicle_dataset dan "
        "aryadytm/vehicle-classification-512x512 (Hugging Face).", "",
        "## Deploy ke Streamlit Community Cloud", "",
        "1. Unggah isi folder ini ke repo GitHub (publik).",
        "2. Buka https://share.streamlit.io > *Create app* > pilih repo, branch `main`, main file `app.py`.",
        f"3. *Advanced settings* > Python **{py}** (harus sama dengan saat training), lalu *Deploy*.", "",
        "Jalankan lokal: `pip install -r requirements.txt` lalu `streamlit run app.py`.", ""]))

    shutil.make_archive("wheelscan_deploy", "zip", DEPLOY)
    print("\nFolder deploy/ dan wheelscan_deploy.zip siap diunggah ke GitHub (Streamlit Community Cloud).")
    print(f"Python di Streamlit Cloud: {py}")
    print("requirements.txt:\n  " + "\n  ".join(req))
    sizes = {p.relative_to(DEPLOY).as_posix(): p.stat().st_size / 1e6 for p in DEPLOY.rglob("*") if p.is_file()}
    print("File terbesar: " + ", ".join(f"{k} {v:.1f} MB" for k, v in sorted(sizes.items(), key=lambda x: -x[1])[:4]))
    big = [k for k, v in sizes.items() if v >= GITHUB_LIMIT_MB]
    if big:
        print(f"PERINGATAN: {big} >= {GITHUB_LIMIT_MB} MB, ditolak GitHub.")

if __name__ == "__main__":
    main()
