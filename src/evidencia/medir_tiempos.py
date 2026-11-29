#!/usr/bin/env python3
"""Mide el tiempo por imagen de HSV y de la red (MLP) sobre el mismo fotograma.

Uso (con el workspace cargado):
    python3 medir_tiempos.py                 # fotograma sintetico 640x480
    python3 medir_tiempos.py captura.png     # o una imagen real de la camara
Los dos metodos hacen el trabajo completo de un fotograma, igual que el nodo:
  HSV: tres mascaras de color + contornos (+ separacion de cubos fundidos).
  IA : candidatos por saturacion + clasificacion de cada recorte con la red.
"""
import sys
import time

import cv2
import numpy as np

from robx7_vision.classifier import (
    HSV_RANGES, MlpClassifier, candidates_from_mask, classify_candidates,
)
from robx7_vision.color_detector import default_model_path

N = 500


def synthetic_frame():
    frame = np.full((480, 640, 3), (59, 97, 140), np.uint8)
    for (x, y, bgr) in [(300, 200, (0, 0, 255)), (360, 240, (0, 255, 0)),
                        (420, 300, (255, 0, 0)), (330, 320, (0, 0, 255))]:
        frame[y:y + 24, x:x + 24] = bgr
    return frame


def hsv_pipeline(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)
    found = []
    for color, ranges in HSV_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low, high))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        found += [(color, c) for c in candidates_from_mask(mask)]
    return found


def timeit(fn):
    for _ in range(20):                      # calentamiento
        fn()
    t = []
    for _ in range(N):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(t)), float(np.std(t)), float(np.percentile(t, 95))


def main():
    frame = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else synthetic_frame()
    if frame is None:
        raise SystemExit('No pude leer la imagen')
    net = MlpClassifier.load(default_model_path())
    print(f'Fotograma {frame.shape[1]}x{frame.shape[0]}, {N} repeticiones')
    print(f'HSV: {len(hsv_pipeline(frame))} objetos')
    print(f'IA : {len(classify_candidates(frame, net))} objetos')
    for name, fn in (('HSV', lambda: hsv_pipeline(frame)),
                     ('IA ', lambda: classify_candidates(frame, net))):
        mean, std, p95 = timeit(fn)
        print(f'{name}: {mean:.2f} ms por imagen (desv. {std:.2f}, p95 {p95:.2f})')


if __name__ == '__main__':
    main()
