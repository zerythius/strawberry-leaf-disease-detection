"""Uji model TFLite pada foto daun stroberi (bisa dijalankan OFFLINE di laptop).

Contoh pemakaian:
    python uji_lapangan.py --model model_stroberi.tflite --labels labels.json --images field_test

Struktur folder foto:
  - Jika foto ada di subfolder bernama kelas (field_test/leaf_spot/..., field_test/healthy/...),
    skrip menghitung accuracy, precision, recall, Macro F1, dan confusion matrix.
  - Jika foto ada di satu folder biasa, skrip hanya menulis prediksi.

Kebutuhan (pasang SEBELUM berangkat, butuh internet): pip install tensorflow
Pakai labels.json dan model .tflite dari RUN YANG SAMA (urutan kelas harus sama).
"""
import argparse
import csv
import json
import pathlib

import numpy as np
import tensorflow as tf

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path, size):
    img = tf.io.read_file(str(path))
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, (size, size))  # sama dengan saat pelatihan
    return tf.expand_dims(img, 0).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="file .tflite")
    ap.add_argument("--labels", required=True, help="file labels.json")
    ap.add_argument("--images", required=True, help="folder foto")
    ap.add_argument("--out", default="hasil_uji.csv", help="file CSV hasil")
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="di bawah nilai ini prediksi ditandai 'tidak yakin'")
    args = ap.parse_args()

    with open(args.labels, encoding="utf-8") as f:
        labels = json.load(f)

    interp = tf.lite.Interpreter(model_path=args.model)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    size = int(inp["shape"][1])

    root = pathlib.Path(args.images)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS)
    print(f"{len(files)} foto ditemukan di {root}")

    rows = []
    for p in files:
        try:
            x = load_image(p, size)
        except Exception as e:  # foto rusak
            print("Dilewati:", p.name, "-", e)
            continue
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        prob = interp.get_tensor(out["index"])[0]
        order = prob.argsort()[::-1]
        conf = float(prob[order[0]])
        true = p.parent.name if p.parent.name in labels else ""
        rows.append({
            "file": str(p.relative_to(root)),
            "label_sebenarnya": true,
            "prediksi": labels[order[0]],
            "keyakinan": round(conf, 4),
            "status": "tidak yakin" if conf < args.threshold else "",
            "top3": "; ".join(f"{labels[i]} {prob[i] * 100:.1f}%" for i in order[:3]),
        })

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["file"])
        w.writeheader()
        w.writerows(rows)
    print("Hasil per foto disimpan di:", args.out)

    labeled = [r for r in rows if r["label_sebenarnya"]]
    if not labeled:
        print("Tidak ada subfolder kelas yang cocok dengan labels.json, ringkasan metrik dilewati.")
        return

    k = len(labels)
    idx = {name: i for i, name in enumerate(labels)}
    cm = np.zeros((k, k), dtype=int)
    for r in labeled:
        cm[idx[r["label_sebenarnya"]], idx[r["prediksi"]]] += 1

    acc = np.trace(cm) / cm.sum()
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(k), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(k), where=cm.sum(axis=1) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    present = cm.sum(axis=1) > 0  # Macro F1 hanya dari kelas yang punya foto

    print(f"\nJumlah foto berlabel : {cm.sum()}")
    print(f"Accuracy             : {acc:.4f}")
    print(f"Macro F1 (kelas ada) : {f1[present].mean():.4f}")
    print(f"\n{'kelas':25s} {'foto':>5s} {'precision':>10s} {'recall':>8s} {'f1':>6s}")
    for i, name in enumerate(labels):
        print(f"{name:25s} {int(cm[i].sum()):5d} {precision[i]:10.3f} {recall[i]:8.3f} {f1[i]:6.3f}")

    print("\nConfusion matrix (baris = sebenarnya, kolom = prediksi):")
    print(" " * 25 + " ".join(f"{n[:10]:>10s}" for n in labels))
    for i, name in enumerate(labels):
        print(f"{name:25s}" + " ".join(f"{v:10d}" for v in cm[i]))

    unsure = sum(1 for r in labeled if r["status"])
    print(f"\nPrediksi 'tidak yakin' (keyakinan < {args.threshold}): {unsure} dari {len(labeled)} foto")


if __name__ == "__main__":
    main()
