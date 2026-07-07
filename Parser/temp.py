# flatten_for_partition.py — junta exports por-terraza en dataset/images + dataset/labels (Windows-safe)
import re, shutil, time
from pathlib import Path

SRC = Path(".").resolve()                      # ejecutar desde dentro de Parser/
OUT = SRC / "dataset"
IMG_OUT = OUT / "images"; IMG_OUT.mkdir(parents=True, exist_ok=True)
LBL_OUT = OUT / "labels"; LBL_OUT.mkdir(parents=True, exist_ok=True)

STEM_RE  = re.compile(r"^\d+-ST\d+_", re.IGNORECASE)   # 1-ST5_... ; excluye train.txt/data.yaml
IMG_EXTS = {".jpg", ".jpeg", ".png"}
RETRIES  = 5

def safe_copy(src, dst):
    if dst.exists():
        return "skip"                          # ya está: no re-copiar (evita locks al sobrescribir)
    for attempt in range(RETRIES):
        try:
            shutil.copy2(src, dst); return "ok"
        except PermissionError:
            time.sleep(0.5 * (attempt + 1))    # lock transitorio (OneDrive/antivirus/preview)
    return "locked"

imgs = lbls = skipped = 0
locked = []
for p in SRC.rglob("*"):
    if not p.is_file() or not STEM_RE.match(p.name):
        continue
    if OUT in p.parents:                       # NO recorrer nuestra propia salida
        continue
    if p.suffix.lower() in IMG_EXTS:
        r = safe_copy(p, IMG_OUT / p.name)
    elif p.suffix.lower() == ".txt":
        r = safe_copy(p, LBL_OUT / p.name)
    else:
        continue
    if   r == "ok" and p.suffix.lower() == ".txt": lbls += 1
    elif r == "ok": imgs += 1
    elif r == "skip": skipped += 1
    elif r == "locked": locked.append(p)

print(f"{imgs} imagenes copiadas, {lbls} etiquetas copiadas, {skipped} ya existian")
if locked:
    print(f"\n[!] {len(locked)} archivo(s) bloqueado(s) por otro proceso (OneDrive/preview/antivirus):")
    for p in locked[:10]: print("   ", p)
    print("   -> cierra visores/preview, pausa OneDrive, y vuelve a correr (solo copia lo que falte).")