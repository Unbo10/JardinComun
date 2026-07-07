"""
partition.py — Preparación de datos y particiones para JardínComún.

Segmentación de instancias (plantas y materas) con Ultralytics YOLO.

Genera las dos particiones acordadas:

  Objetivo 1  ─ terraza YA anotada → predecir imágenes futuras de esa terraza.
                Validación cruzada temporal con ventana creciente (forward-chaining)
                + test final = la ÚLTIMA imagen de cada terraza.

  Objetivo 2  ─ terraza NUEVA no anotada → generalizar a terrazas arbitrarias.
                Leave-One-Terrace-Out (LOTO): se deja una terraza COMPLETA fuera.

Idea clave: hay UN SOLO modelo para todas las terrazas. El modelo nunca "sabe"
qué es una terraza; la terraza solo se usa aquí, en el código, para decidir a
qué split (train / val / test) va cada imagen. "Alimentar 6 terrazas al mismo
modelo" = juntar (pool) las imágenes de todas las terrazas en la misma carpeta
de entrenamiento.

Formato de nombre esperado:  1-ST1_Sep_1-5_2025.JPG
    - "1"        → número de imagen (orden cronológico, ya vienen ordenadas)
    - "ST1"      → terraza 1
    - "Sep_1-5_2025" → fecha (solo informativa; el orden lo da el número)
"""

from __future__ import annotations

import argparse
import re
import shutil
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = ("plant", "pot")  # 0: planta, 1: matera

# 1-ST1_Sep_1-5_2025.JPG  → num=1, terrace=1, date=Sep_1-5_2025
FNAME_RE = re.compile(
    r"^(?P<num>\d+)-ST(?P<terrace>\d+)_(?P<date>.+)\.(?P<ext>jpe?g|png)$",
    re.IGNORECASE,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Parser de nombres de archivo
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Sample:
    path: Path      # ruta a la imagen
    terrace: int    # ST{terrace}
    num: int        # número de imagen = orden cronológico
    date: str       # p.ej. "Sep_1-5_2025"

    @property
    def stem(self) -> str:
        return self.path.stem


def parse_filename(path: Path) -> Sample | None:
    m = FNAME_RE.match(path.name)
    if not m:
        return None
    return Sample(path=path, terrace=int(m["terrace"]), num=int(m["num"]), date=m["date"])


def scan_images(images_dir: Path) -> dict[int, list[Sample]]:
    """Devuelve {terraza: [Sample, ...]} ordenado cronológicamente (por num)."""
    images_dir = Path(images_dir)
    if not images_dir.exists():
        raise SystemExit(f"[error] la carpeta de imágenes no existe: {images_dir.resolve()}")

    by_terrace: dict[int, list[Sample]] = defaultdict(list)
    seen_files = 0
    bad_name: list[str] = []
    for p in sorted(images_dir.rglob("*")):
        if not p.is_file():
            continue
        seen_files += 1
        if p.suffix.lower() not in IMG_EXTS:
            continue
        s = parse_filename(p)
        if s is None:
            bad_name.append(p.name)
            continue
        by_terrace[s.terrace].append(s)
    for t in by_terrace:
        by_terrace[t].sort(key=lambda s: s.num)

    if not by_terrace:
        print(f"[error] 0 imágenes reconocidas en {images_dir.resolve()}")
        print(f"        archivos encontrados en la carpeta: {seen_files}")
        if bad_name:
            print("        tienen extensión de imagen pero el nombre no encaja, p.ej.:")
            for n in bad_name[:5]:
                print("           ", n)
            print("        esperado: <num>-ST<terraza>_<fecha>.jpg   (p.ej. 1-ST5_Sep_1-5_2025.JPG)")
        else:
            print("        ningún .jpg/.jpeg/.png en la carpeta")
            print("        ¿otra extensión (.tif, .tiff) o la carpeta equivocada?")
    return dict(sorted(by_terrace.items()))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Objetivo 1 — partición temporal
# ─────────────────────────────────────────────────────────────────────────────
def temporal_final_split(by_terrace: dict[int, list[Sample]]):
    """
    Test final = última imagen de cada terraza (la fecha más reciente).
    Train = todas las imágenes anteriores, de TODAS las terrazas, juntas.
    Con 6 terrazas (6+6+6+8+8+8 imgs) esto da train=36, test=6.
    """
    train, test = [], []
    for samples in by_terrace.values():
        if len(samples) < 2:
            train.extend(samples)
            continue
        train.extend(samples[:-1])
        test.append(samples[-1])
    return train, test


def temporal_forward_chaining(by_terrace: dict[int, list[Sample]]):
    """
    Pliegues forward-chaining, agrupando TODAS las terrazas por 'ronda'
    (posición cronológica k). Se reserva la última imagen de cada terraza
    para el test final, así que aquí se trabaja con samples[:-1].

    Pliegue k:  train = rondas [0..k-1] de cada terraza  (pooled)
                val   = ronda k de cada terraza que la tenga  (pooled)

    Como las terrazas tienen distinto número de imágenes (6 vs 8), las rondas
    tardías simplemente incluyen solo las terrazas que llegan hasta ahí.
    Rinde (k, train, val).

    Nota: alinea por POSICIÓN. Si las terrazas empezaron a fotografiarse en
    fechas distintas, alinear por la fecha parseada en lugar del índice.
    """
    usable = {t: s[:-1] for t, s in by_terrace.items() if len(s) >= 2}
    if not usable:
        return
    max_len = max(len(v) for v in usable.values())
    for k in range(1, max_len):
        train, val = [], []
        for samples in usable.values():
            if k < len(samples):
                train.extend(samples[:k])
                val.append(samples[k])
            else:
                # esta terraza es más corta: todas sus imágenes son "pasado" → train
                train.extend(samples)
        yield k, train, val


# ─────────────────────────────────────────────────────────────────────────────
# 3. Objetivo 2 — Leave-One-Terrace-Out
# ─────────────────────────────────────────────────────────────────────────────
def leave_one_terrace_out(by_terrace: dict[int, list[Sample]], with_val: bool = True):
    """
    Deja una terraza COMPLETA como test. Opcionalmente separa OTRA terraza
    completa como validación (para elegir hiperparámetros sin filtrar el test).
    Rinde dict con test_terrace, val_terrace, train, val, test.
    """
    terraces = list(by_terrace.keys())
    n = len(terraces)
    for i, held in enumerate(terraces):
        val_t = terraces[(i + 1) % n] if (with_val and n > 2) else None
        train, val, test = [], [], []
        for t, samples in by_terrace.items():
            if t == held:
                test.extend(samples)
            elif t == val_t:
                val.extend(samples)
            else:
                train.extend(samples)
        yield {"test_terrace": held, "val_terrace": val_t,
               "train": train, "val": val, "test": test}


# ─────────────────────────────────────────────────────────────────────────────
# 4. Materializar un split en la estructura de carpetas de YOLO
# ─────────────────────────────────────────────────────────────────────────────
def _place(src: Path, dst: Path, link: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        dst.symlink_to(Path(src).resolve())
    else:
        shutil.copy2(src, dst)


def materialize(split_map: dict[str, list[Sample]], out_dir: Path,
                labels_dir: Path, link: bool = True) -> Path:
    """
    Crea out_dir/images/{split}/ y out_dir/labels/{split}/ enlazando cada imagen
    y su .txt (mismo stem). `labels_dir` contiene las etiquetas en formato
    YOLO-seg (ver sección 6). Por defecto usa symlinks (rápido, sin duplicar).
    """
    out_dir = Path(out_dir)
    missing = 0
    for split, samples in split_map.items():
        if not samples:
            continue
        img_dst = out_dir / "images" / split
        lbl_dst = out_dir / "labels" / split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        for s in samples:
            _place(s.path, img_dst / s.path.name, link)
            lbl_src = Path(labels_dir) / f"{s.stem}.txt"
            if lbl_src.exists():
                _place(lbl_src, lbl_dst / lbl_src.name, link)
            else:
                missing += 1
                print(f"[aviso] falta etiqueta: {lbl_src}")
    if missing:
        print(f"[aviso] {missing} etiqueta(s) faltante(s) en este split")
    return out_dir


def write_data_yaml(out_dir: Path, names=CLASS_NAMES, has_test: bool = False) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"path: {out_dir.resolve()}", "train: images/train", "val: images/val"]
    if has_test:
        lines.append("test: images/test")
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


# ─────────────────────────────────────────────────────────────────────────────
# 5. Entrenamiento + validación con Ultralytics YOLO
# ─────────────────────────────────────────────────────────────────────────────
def train_and_val(data_yaml: Path, weights: str = "yolo26n-seg.pt",
                  epochs: int = 200, imgsz: int = 1280, name: str = "fold",
                  project: str = "runs_jardincomun"):
    """
    Ajuste fino de un modelo de segmentación preentrenado en COCO.
    Los aumentos se aplican SOLO al set de entrenamiento (los hace YOLO internamente).
    Alternativa conservadora y muy probada: weights="yolo11n-seg.pt".
    """
    from ultralytics import YOLO  # import local: el resto del archivo corre sin ultralytics

    model = YOLO(weights)
    model.train(
        data=str(data_yaml), epochs=epochs, imgsz=imgsz,
        project=project, name=name,
        # aumentos: vista cenital → rotaciones y flips son "gratis"
        degrees=180.0, fliplr=0.5, flipud=0.5,
        hsv_s=0.7, hsv_v=0.4,      # saturación / brillo (≈ "saturar")
        translate=0.1, scale=0.5,  # zoom / recorte (≈ "recortes")
        # pocos datos: batch pequeño y paciencia alta
        batch=8, patience=50,
    )
    metrics = model.val(project=project, name=f"{name}_val")
    return _seg_metrics(metrics)


def _seg_metrics(metrics) -> dict:
    """Extrae mAP de máscara y de caja de forma tolerante a versiones."""
    out = {}
    try:
        out["mask_mAP50-95"] = float(metrics.seg.map)
        out["mask_mAP50"] = float(metrics.seg.map50)
    except Exception:
        pass
    try:
        out["box_mAP50-95"] = float(metrics.box.map)
    except Exception:
        pass
    return out


def print_aggregate(title: str, per_fold: list[dict]) -> None:
    """Reporta media ± desviación entre pliegues (obligatorio con tan pocos datos)."""
    print(f"\n=== {title} — {len(per_fold)} pliegues ===")
    keys = sorted({k for d in per_fold for k in d})
    for k in keys:
        vals = [d[k] for d in per_fold if k in d]
        if not vals:
            continue
        mean = statistics.mean(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        print(f"  {k:<14} {mean:.4f} ± {std:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. (Opcional) Conversión CVAT/COCO → YOLO-seg
# ─────────────────────────────────────────────────────────────────────────────
def coco_to_yolo(coco_dir: Path, out_dir: Path) -> None:
    """
    Si exportas desde CVAT en formato COCO Instance Segmentation, convierte a
    YOLO-seg (un .txt por imagen con polígonos normalizados). use_segments=True
    conserva las máscaras (no solo las cajas).

    OJO con las materas: en CVAT están como elipses; expórtalas como polígono
    (máscara) para que la segmentación las conserve. Cada .txt resultante lleva
    el mismo stem que su imagen y va en `labels_dir` para materialize().
    """
    from ultralytics.data.converter import convert_coco
    convert_coco(labels_dir=str(coco_dir), save_dir=str(out_dir),
                 use_segments=True, cls91to80=False)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Driver
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Particiones JardínComún (Obj.1 y Obj.2)")
    ap.add_argument("--images", required=True, type=Path, help="carpeta con las imágenes")
    ap.add_argument("--labels", required=True, type=Path, help="carpeta con los .txt YOLO-seg")
    ap.add_argument("--work", default=Path("datasets"), type=Path, help="carpeta de salida")
    ap.add_argument("--train", action="store_true", help="además de particionar, entrena YOLO")
    ap.add_argument("--copy", action="store_true", help="copiar en vez de symlink")
    args = ap.parse_args()

    by_terrace = scan_images(args.images)
    if not by_terrace:
        raise SystemExit("Abortado: no hay imágenes que particionar (ver el mensaje de arriba).")
    print("Terrazas encontradas:")
    for t, s in by_terrace.items():
        print(f"  ST-{t}: {len(s)} imágenes  ({s[0].date} … {s[-1].date})")
    total = sum(len(s) for s in by_terrace.values())
    print(f"  Total anotadas: {total}\n")

    link = not args.copy

    # ── Objetivo 1: forward-chaining + test final ──────────────────────────
    print("OBJETIVO 1 — partición temporal (forward-chaining)")
    obj1_metrics = []
    for k, train, val in temporal_forward_chaining(by_terrace):
        fold_dir = args.work / "obj1_forward" / f"fold_{k}"
        materialize({"train": train, "val": val}, fold_dir, args.labels, link)
        yaml = write_data_yaml(fold_dir)
        print(f"  [fold {k}] train={len(train):>2}  val={len(val):>2}")
        if args.train:
            obj1_metrics.append(train_and_val(yaml, name=f"obj1_fold{k}"))
    if obj1_metrics:
        print_aggregate("Objetivo 1 (validación forward-chaining)", obj1_metrics)

    train, test = temporal_final_split(by_terrace)
    final_dir = args.work / "obj1_final"
    materialize({"train": train, "val": test, "test": test}, final_dir, args.labels, link)
    write_data_yaml(final_dir, has_test=True)
    print(f"  [test final] train={len(train)}  test={len(test)} (última de cada terraza)\n")

    # ── Objetivo 2: Leave-One-Terrace-Out ──────────────────────────────────
    print("OBJETIVO 2 — Leave-One-Terrace-Out")
    obj2_metrics = []
    for fold in leave_one_terrace_out(by_terrace):
        held = fold["test_terrace"]
        fold_dir = args.work / "obj2_loto" / f"held_ST{held}"
        materialize({"train": fold["train"], "val": fold["val"], "test": fold["test"]},
                    fold_dir, args.labels, link)
        write_data_yaml(fold_dir, has_test=True)
        print(f"  [test ST-{held}] train={len(fold['train']):>2}  "
              f"val={len(fold['val']):>2}  test={len(fold['test']):>2}")
        if args.train:
            yaml = fold_dir / "data.yaml"
            obj2_metrics.append(train_and_val(yaml, name=f"obj2_heldST{held}"))
    if obj2_metrics:
        print_aggregate("Objetivo 2 (Leave-One-Terrace-Out)", obj2_metrics)


if __name__ == "__main__":
    main()