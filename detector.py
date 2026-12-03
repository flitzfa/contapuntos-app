"""
El "corazón": carga el modelo, detecta los puntos en una imagen y dibuja
un puntito numerado sobre cada uno. Comparte la misma lógica de agrupación
y ordenamiento por aguja (recta o curva) que la app de Android.
"""
from collections import deque
import math
from pathlib import Path

import cv2

import config

_modelo = None
_ruta_modelo = None


def cargar_modelo(ruta=None):
    global _modelo, _ruta_modelo
    ruta = Path(ruta) if ruta is not None else config.MODELO_FINAL
    if _modelo is None or _ruta_modelo != ruta:
        from ultralytics import YOLO
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}. Entrená primero con 2_entrenar.py")
        _modelo = YOLO(str(ruta), task="detect")
        _ruta_modelo = ruta
    return _modelo


def tamanio_entrenado(modelo):
    """Usa el mismo tamaño de imagen con el que se entrenó (si no, cuenta mal)."""
    try:
        return int(modelo.ckpt["train_args"]["imgsz"])
    except Exception:
        return config.TAMANIO_IMAGEN


def _angulo_aguja(puntos):
    mx = sum(p[0] for p in puntos) / len(puntos)
    my = sum(p[1] for p in puntos) / len(puntos)
    sxx = sum((p[0] - mx) ** 2 for p in puntos)
    syy = sum((p[1] - my) ** 2 for p in puntos)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in puntos)
    return 0.5 * math.atan2(2 * sxy, sxx - syy)


def ordenar_aguja(puntos):
    """Ordena los puntos de una aguja (recta o curva/circular) de punta a punta:
    de izquierda a derecha, o de arriba a abajo si está parada."""
    n = len(puntos)
    if n < 2:
        return list(puntos)
    if n == 2:
        a, b = puntos
        dx, dy = b[0] - a[0], b[1] - a[1]
        largo = math.hypot(dx, dy)
        if dx < -0.05 * largo or (abs(dx) <= 0.05 * largo and dy < 0):
            return [b, a]
        return [a, b]

    # Árbol de expansión mínima (Prim)
    en_arbol = [False] * n
    dist_min = [float("inf")] * n
    padre = [-1] * n
    adj = [[] for _ in range(n)]
    dist_min[0] = 0.0

    for _ in range(n):
        u = -1
        mejor = float("inf")
        for i in range(n):
            if not en_arbol[i] and dist_min[i] < mejor:
                mejor = dist_min[i]
                u = i
        if u < 0:
            break
        en_arbol[u] = True
        if padre[u] >= 0:
            adj[u].append(padre[u])
            adj[padre[u]].append(u)
        ux, uy = puntos[u][0], puntos[u][1]
        for v in range(n):
            if en_arbol[v]:
                continue
            d = math.hypot(ux - puntos[v][0], uy - puntos[v][1])
            if d < dist_min[v]:
                dist_min[v] = d
                padre[v] = u

    def mas_lejano(inicio):
        dist = [-1.0] * n
        prev = [-1] * n
        cola = deque([inicio])
        dist[inicio] = 0.0
        lejano = inicio
        while cola:
            u = cola.popleft()
            if dist[u] > dist[lejano]:
                lejano = u
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + math.hypot(puntos[u][0] - puntos[v][0], puntos[u][1] - puntos[v][1])
                    prev[v] = u
                    cola.append(v)
        return lejano, prev

    extremo_a, _ = mas_lejano(0)
    extremo_b, prev_b = mas_lejano(extremo_a)

    columna = []
    cur = extremo_b
    while cur >= 0:
        columna.append(cur)
        cur = prev_b[cur]
    columna.reverse()

    primero, ultimo = puntos[columna[0]], puntos[columna[-1]]
    dx, dy = ultimo[0] - primero[0], ultimo[1] - primero[1]
    largo = math.hypot(dx, dy)
    if largo > 1e-3:
        ux, uy = dx / largo, dy / largo
        if ux < -0.05 or (abs(ux) <= 0.05 and uy < 0):
            columna.reverse()
    else:
        ang = _angulo_aguja(puntos)
        cx, cy = math.cos(ang), math.sin(ang)
        if (puntos[columna[1]][0] - primero[0]) * cx + (puntos[columna[1]][1] - primero[1]) * cy < 0:
            columna.reverse()

    en_columna = set(columna)
    visitado = [False] * n
    resultado = []

    def agregar_rama(u):
        visitado[u] = True
        resultado.append(puntos[u])
        vecinos = sorted(
            (v for v in adj[u] if not visitado[v] and v not in en_columna),
            key=lambda v: math.hypot(puntos[v][0] - puntos[u][0], puntos[v][1] - puntos[u][1]),
        )
        for v in vecinos:
            agregar_rama(v)

    for u in columna:
        if not visitado[u]:
            visitado[u] = True
            resultado.append(puntos[u])
            ramas = sorted(
                (v for v in adj[u] if not visitado[v] and v not in en_columna),
                key=lambda v: math.hypot(puntos[v][0] - puntos[u][0], puntos[v][1] - puntos[u][1]),
            )
            for v in ramas:
                agregar_rama(v)
    return resultado


def agujas(puntos):
    """Separa los puntos por aguja y ordena cada una de punta a punta."""
    n = len(puntos)
    if n < 3:
        return [] if n == 0 else [ordenar_aguja(puntos)]
    vecinos = sorted(
        min(math.hypot(puntos[i][0] - puntos[j][0], puntos[i][1] - puntos[j][1]) for j in range(n) if j != i)
        for i in range(n)
    )
    umbral = max(vecinos[n // 2] * 6.0, 1.0)
    grupo = [-1] * n
    g = 0
    for i in range(n):
        if grupo[i] >= 0:
            continue
        grupo[i] = g
        pila = [i]
        while pila:
            a = pila.pop()
            for j in range(n):
                if grupo[j] < 0 and math.hypot(puntos[a][0] - puntos[j][0], puntos[a][1] - puntos[j][1]) <= umbral:
                    grupo[j] = g
                    pila.append(j)
        g += 1
    grupos = [ordenar_aguja([puntos[i] for i in range(n) if grupo[i] == k]) for k in range(g)]
    grupos.sort(key=lambda grp: (grp[0][0], grp[0][1]))
    return grupos


def detectar(imagen_bgr, confianza=config.CONFIANZA_DEFECTO, imgsz=None, iou=config.SOLAPAMIENTO, ruta_modelo=None):
    """Devuelve una lista de puntos: [(x, y, confianza), ...] agrupados por aguja y ordenados de punta a punta."""
    modelo = cargar_modelo(ruta_modelo)
    r = modelo.predict(imagen_bgr, conf=confianza, imgsz=imgsz or tamanio_entrenado(modelo),
                       iou=iou, max_det=config.MAX_DETECCIONES, verbose=False)[0]
    puntos = []
    for caja, conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        x0, y0, x1, y1 = caja
        puntos.append((float((x0 + x1) / 2), float((y0 + y1) / 2), float(conf)))
    return [p for grp in agujas(puntos) for p in grp]


def dibujar(imagen_bgr, puntos, numerar=True):
    """Dibuja un círculo por punto y, si entra, su número. Devuelve una copia."""
    img = imagen_bgr.copy()
    h, w = img.shape[:2]
    radio = max(3, int(min(h, w) / 160))
    fuente = max(0.35, min(h, w) / 1600)
    for i, (x, y, conf) in enumerate(puntos, start=1):
        # color de verde (seguro) a naranja (dudoso) según la confianza
        color = (0, int(140 + 115 * conf), int(255 * (1 - conf)))
        cv2.circle(img, (int(x), int(y)), radio, color, -1)
        cv2.circle(img, (int(x), int(y)), radio, (0, 0, 0), 1)
        if numerar:
            cv2.putText(img, str(i), (int(x) + radio, int(y) - radio),
                        cv2.FONT_HERSHEY_SIMPLEX, fuente, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(img, str(i), (int(x) + radio, int(y) - radio),
                        cv2.FONT_HERSHEY_SIMPLEX, fuente, (40, 40, 40), 1, cv2.LINE_AA)
    # cartel con el total
    texto = f"{len(puntos)} puntos"
    escala = max(0.8, min(h, w) / 600)
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    cv2.rectangle(img, (10, 10), (30 + tw, 30 + th), (255, 255, 255), -1)
    cv2.putText(img, texto, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, escala, (30, 30, 30), 2, cv2.LINE_AA)
    return img
