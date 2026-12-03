"""
Evalúa la precisión real de conteo del detector (modelo .pt o .onnx).

Uso:
    python evaluar.py                              (evalúa el .pt en datos/unificado/valid)
    python evaluar.py --modelo modelos/detector_puntos.onnx
    python evaluar.py --rotadas                    (mide también con las fotos giradas 90°, aguja parada)
    python evaluar.py --barrido                    (busca la mejor combinación de confianza e IoU)
    python evaluar.py --csv fotos_prueba/conteos.csv   (evalúa fotos propias con columnas archivo,puntos)
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import time

import cv2
import numpy as np

import config
import detector

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def cargar_pares_valid():
    dir_img = config.CARPETA_DATASET / "valid" / "images"
    dir_lbl = config.CARPETA_DATASET / "valid" / "labels"
    if not dir_img.exists():
        raise SystemExit(f"No existe {dir_img}. Corré primero 1_descargar_datasets.py")
    pares = []
    for img in sorted(dir_img.iterdir()):
        if img.suffix.lower() not in EXT:
            continue
        lbl = dir_lbl / (img.stem + ".txt")
        reales = len([l for l in lbl.read_text().splitlines() if l.strip()]) if lbl.exists() else 0
        grupo = img.stem.split("__")[0] if "__" in img.stem else "general"
        pares.append((img, reales, grupo))
    return pares


def cargar_pares_csv(ruta_csv):
    ruta_csv = Path(ruta_csv)
    base = ruta_csv.parent
    pares = []
    with ruta_csv.open(encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            img = base / fila["archivo"]
            if not img.exists():
                print(f"[aviso] No existe {img}, la salteo.")
                continue
            pares.append((img, int(fila["puntos"]), ruta_csv.stem))
    return pares


class CorredorONNX:
    """Corre un modelo .onnx con onnxruntime en CPU (igual que la app Android)."""

    def __init__(self, ruta):
        import onnxruntime as ort

        self.sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
        inp = self.sesion.get_inputs()[0]
        self.entrada = inp.name
        self.lado = int(inp.shape[2])
        self.dtype = np.float16 if inp.type == "tensor(float16)" else np.float32

    def contar(self, bgr, conf, iou):
        h, w = bgr.shape[:2]
        r = min(self.lado / w, self.lado / h)
        nw, nh = round(w * r), round(h * r)
        px, py = (self.lado - nw) // 2, (self.lado - nh) // 2

        lienzo = np.full((self.lado, self.lado, 3), 114, dtype=np.uint8)
        lienzo[py : py + nh, px : px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(lienzo, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(self.dtype) / np.array(255.0, dtype=self.dtype)

        salida = self.sesion.run(None, {self.entrada: rgb})[0][0].astype(np.float32)  # [5, n]
        confs = salida[4]
        mask = confs >= conf
        if not np.any(mask):
            return 0
        c = confs[mask]
        cx, cy, bw, bh = salida[0, mask], salida[1, mask], salida[2, mask], salida[3, mask]
        x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        orden = np.argsort(-c)
        quedan = []
        areas = bw * bh
        for i in orden:
            ok = True
            for j in quedan:
                iw = min(x1[i], x1[j]) - max(x0[i], x0[j])
                if iw <= 0:
                    continue
                ih = min(y1[i], y1[j]) - max(y0[i], y0[j])
                if ih <= 0:
                    continue
                inter = iw * ih
                if inter / (areas[i] + areas[j] - inter) > iou:
                    ok = False
                    break
            if ok:
                quedan.append(i)
                if len(quedan) >= config.MAX_DETECCIONES:
                    break
        return len(quedan)


def evaluar(pares, ruta_modelo, conf, iou, rotar=False):
    ruta_modelo = Path(ruta_modelo)
    es_onnx = ruta_modelo.suffix.lower() == ".onnx"
    corredor_onnx = CorredorONNX(ruta_modelo) if es_onnx else None
    if not es_onnx:
        detector.cargar_modelo(ruta_modelo)

    por_grupo = defaultdict(list)
    tiempos = []
    for img_path, real, grupo in pares:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        if rotar:
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        t0 = time.perf_counter()
        if es_onnx:
            pred = corredor_onnx.contar(bgr, conf, iou)
        else:
            pred = len(detector.detectar(bgr, confianza=conf, iou=iou, ruta_modelo=ruta_modelo))
        tiempos.append((time.perf_counter() - t0) * 1000)
        por_grupo[grupo].append((real, pred, img_path.name))

    titulo = f"{ruta_modelo.name} | conf={conf:.2f}, iou={iou:.2f}" + (" [ROTADAS 90°]" if rotar else "")
    print(f"\n=== {titulo} ===")
    todos = []
    maes_grupo = []
    for grupo, items in sorted(por_grupo.items()):
        errores = [abs(p - r) for r, p, _ in items]
        sesgo = sum(p - r for r, p, _ in items) / len(items)
        mae = sum(errores) / len(items)
        exactas = sum(1 for e in errores if e == 0) * 100 / len(items)
        tol1 = sum(1 for e in errores if e <= 1) * 100 / len(items)
        maes_grupo.append(mae)
        todos.extend(items)
        print(f"  {grupo:30s} (n={len(items):3d}): MAE={mae:.2f} pts | exactas={exactas:5.1f}% | ±1={tol1:5.1f}% | sesgo={sesgo:+.2f}")

    errores_all = [abs(p - r) for r, p, _ in todos]
    mae_total = sum(errores_all) / len(todos)
    mae_bal = sum(maes_grupo) / len(maes_grupo)
    exactas_all = sum(1 for e in errores_all if e == 0) * 100 / len(todos)
    tol1_all = sum(1 for e in errores_all if e <= 1) * 100 / len(todos)
    ms = sum(tiempos) / len(tiempos)
    print(f"  {'TOTAL':30s} (n={len(todos):3d}): MAE={mae_total:.2f} (bal={mae_bal:.2f}) | exactas={exactas_all:5.1f}% | ±1={tol1_all:5.1f}% | {ms:.1f} ms/img")
    return mae_bal, mae_total, ms


def main():
    p = argparse.ArgumentParser(description="Mide el error real de conteo del detector.")
    p.add_argument("--modelo", default=str(config.MODELO_FINAL), help="ruta al .pt o .onnx")
    p.add_argument("--conf", type=float, default=config.CONFIANZA_DEFECTO)
    p.add_argument("--iou", type=float, default=config.SOLAPAMIENTO)
    p.add_argument("--rotadas", action="store_true", help="evalúa también las fotos giradas 90° (aguja parada)")
    p.add_argument("--barrido", action="store_true", help="prueba combinaciones de conf e iou")
    p.add_argument("--csv", help="CSV propio con columnas: archivo,puntos")
    args = p.parse_args()

    pares = cargar_pares_csv(args.csv) if args.csv else cargar_pares_valid()
    if not pares:
        raise SystemExit("No hay imágenes para evaluar.")

    if args.barrido:
        mejor = None
        for conf in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
            for iou in (0.30, 0.35, 0.40, 0.45, 0.50):
                mae_bal, mae_tot, _ = evaluar(pares, args.modelo, conf, iou)
                if mejor is None or mae_bal < mejor[0]:
                    mejor = (mae_bal, mae_tot, conf, iou)
        print(f"\nMejor combinación (MAE balanceado): conf={mejor[2]:.2f}, iou={mejor[3]:.2f} -> MAE bal={mejor[0]:.2f}, total={mejor[1]:.2f}")
    else:
        evaluar(pares, args.modelo, args.conf, args.iou, rotar=False)
        if args.rotadas:
            evaluar(pares, args.modelo, args.conf, args.iou, rotar=True)


if __name__ == "__main__":
    main()
