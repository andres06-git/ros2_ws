"""Clasificadores de recortes de cubos: red neuronal (IA) y HSV (clasico).

Esta parte solo necesita numpy y opencv, asi que el nodo de percepcion puede
usar la red sin instalar scikit-learn ni PyTorch. El entrenamiento
(train_classifier.py) si usa scikit-learn y exporta los pesos a un .npz.

Clases: rojo, verde, azul y fondo (mesa o plataforma, sin cubo).
"""

import json

import cv2
import numpy as np

CLASSES = ('rojo', 'verde', 'azul', 'fondo')
INPUT_SIZE = 24          # los recortes de 48x48 se reducen a 24x24

# --- Metodo clasico: mismas reglas que color_detector.py -------------------
S_MIN = 180
HSV_RANGES = {
    'rojo': [
        (np.array([0, S_MIN, 80]), np.array([10, 255, 255])),
        (np.array([170, S_MIN, 80]), np.array([180, 255, 255])),
    ],
    'verde': [(np.array([35, S_MIN, 60]), np.array([85, 255, 255]))],
    'azul': [(np.array([90, S_MIN, 60]), np.array([135, 255, 255]))],
}
MIN_AREA, MAX_AREA = 450, 2000     # filtro de area del detector


def hsv_classify(crop_bgr):
    """Clasifica un recorte aplicando la segmentacion HSV del detector."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)
    best, best_area = 'fondo', 0.0
    for color, ranges in HSV_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low, high))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area = max((cv2.contourArea(c) for c in contours), default=0.0)
        if MIN_AREA <= area <= MAX_AREA and area > best_area:
            best, best_area = color, area
    return best


# --- Red neuronal (MLP) ----------------------------------------------------

def preprocess(crop_bgr, size=INPUT_SIZE):
    """Recorte BGR -> vector float32 en [0, 1]."""
    small = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA)
    return (small.astype(np.float32) / 255.0).reshape(-1)


class MlpClassifier:
    """Perceptron multicapa con ReLU, solo numpy (inferencia)."""

    def __init__(self, weights, biases, classes, size=INPUT_SIZE):
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]
        self.classes = tuple(str(c) for c in classes)
        self.size = int(size)
        expected = self.size * self.size * 3
        if self.weights[0].shape[0] != expected:
            raise ValueError(
                f'La entrada del modelo ({self.weights[0].shape[0]}) no coincide '
                f'con size={self.size} ({expected}).'
            )
        if self.weights[-1].shape[1] != len(self.classes):
            raise ValueError('Numero de clases distinto al de la capa de salida.')

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        layers = int(data['n_layers'])
        return cls(
            [data[f'W{i}'] for i in range(layers)],
            [data[f'b{i}'] for i in range(layers)],
            json.loads(str(data['classes'])),
            int(data['size']),
        )

    def save(self, path):
        arrays = {'n_layers': np.array(len(self.weights)),
                  'classes': np.array(json.dumps(list(self.classes))),
                  'size': np.array(self.size)}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f'W{i}'], arrays[f'b{i}'] = w, b
        np.savez(path, **arrays)

    @classmethod
    def from_sklearn(cls, model, size=INPUT_SIZE):
        if model.activation != 'relu':
            raise ValueError('Solo se exporta la activacion relu.')
        return cls(model.coefs_, model.intercepts_, model.classes_, size)

    def logits(self, vectors):
        x = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < len(self.weights) - 1:
                x = np.maximum(x, 0.0)
        return x

    def predict_proba(self, crop_bgr):
        z = self.logits(preprocess(crop_bgr, self.size))[0]
        z = np.exp(z - z.max())
        return z / z.sum()

    def predict(self, crop_bgr):
        """Devuelve (clase, confianza)."""
        probs = self.predict_proba(crop_bgr)
        k = int(np.argmax(probs))
        return self.classes[k], float(probs[k])


# --- Candidatos y clasificacion sobre la imagen completa ---------------------

CROP_PX = 48
CANDIDATE_V_MIN = 40


# Un cubo ocupa ~650 px en la imagen (580 a 760 segun la altura). Dos cubos
# vecinos en una plataforma (1 cm de hueco = 4 px) los une el cierre morfologico
# en un solo contorno de ~1300 px: la red lo rechaza (nunca vio dos cubos) y HSV
# lo acepta con el centro a medio camino. Se separan con k-means.
SINGLE_CUBE_AREA = 650.0
SPLIT_AREA = 950.0


def split_blob(blob_mask, n):
    """Separa un contorno relleno en n piezas (k-means sobre sus pixeles).

    Devuelve [{'center_x','center_y','area','bbox'}] con el centro del cuadro
    de cada pieza, ordenadas de izquierda a derecha y de arriba a abajo.
    """
    ys, xs = np.nonzero(blob_mask)
    points = np.column_stack([xs, ys]).astype(np.float32)
    if len(points) < n:
        return []
    cv2.setRNGSeed(1234)                         # resultado repetible
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    _, labels, _ = cv2.kmeans(points, n, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    pieces = []
    for k in range(n):
        pts = points[labels == k]
        if len(pts) == 0:
            continue
        x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
        x1, y1 = int(pts[:, 0].max()), int(pts[:, 1].max())
        w, h = x1 - x0 + 1, y1 - y0 + 1
        pieces.append({'center_x': int(x0 + w / 2), 'center_y': int(y0 + h / 2),
                       'area': float(len(pts)), 'bbox': (x0, y0, w, h)})
    pieces.sort(key=lambda c: (c['center_x'], c['center_y']))
    return pieces


def candidates_from_mask(mask, min_area=MIN_AREA, max_area=MAX_AREA):
    """Candidatos de una mascara binaria; los contornos fundidos se separan."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if area > SPLIT_AREA:
            n = int(min(3, max(2, round(area / SINGLE_CUBE_AREA))))
            blob = np.zeros(mask.shape[:2], np.uint8)
            cv2.drawContours(blob, [contour], -1, 255, -1)
            pieces = split_blob(blob, n)
            if pieces:
                for piece in pieces:
                    piece['siblings'] = [o['bbox'] for o in pieces if o is not piece]
                found.extend(pieces)
                continue
        found.append({'center_x': int(x + w / 2), 'center_y': int(y + h / 2),
                      'area': float(round(area, 2)), 'bbox': (x, y, w, h)})
    return found


def find_candidates(frame_bgr, s_min=S_MIN, v_min=CANDIDATE_V_MIN,
                    min_area=MIN_AREA, max_area=MAX_AREA):
    """Regiones 'coloridas' (saturacion alta) sin decidir de que color son.

    Es la etapa clasica que propone donde buscar; el color lo decide despues
    el clasificador. Las plataformas (S ~ 128) quedan fuera por s_min.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, s_min, v_min]), np.array([180, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return candidates_from_mask(mask, min_area, max_area)


def crop_around(frame_bgr, center_x, center_y, size=CROP_PX):
    """Recorte size x size centrado en el punto, o None si se sale de la imagen."""
    half = size // 2
    x0, y0 = int(center_x) - half, int(center_y) - half
    height, width = frame_bgr.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + size > width or y0 + size > height:
        return None
    return frame_bgr[y0:y0 + size, x0:x0 + size]


def erase_siblings(crop, origin, siblings):
    """Borra del recorte los cubos vecinos (los de un contorno que se separo).

    La red solo vio un cubo por recorte al entrenarse; el vecino se sustituye
    por el color de fondo del recorte (la mediana).
    """
    if not siblings:
        return crop
    out = crop.copy()
    fill = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
    ox, oy = origin
    height, width = crop.shape[:2]
    for (x, y, w, h) in siblings:
        x0, y0 = max(0, x - 2 - ox), max(0, y - 2 - oy)
        x1, y1 = min(width, x + w + 2 - ox), min(height, y + h + 2 - oy)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = fill
    return out


def classify_candidates(frame_bgr, net, min_confidence=0.6, crop_px=CROP_PX):
    """Candidatos clasificados por la red. Descarta 'fondo' y baja confianza."""
    accepted = []
    for cand in find_candidates(frame_bgr):
        crop = crop_around(frame_bgr, cand['center_x'], cand['center_y'], crop_px)
        if crop is None:
            continue
        origin = (int(cand['center_x']) - crop_px // 2,
                  int(cand['center_y']) - crop_px // 2)
        crop = erase_siblings(crop, origin, cand.get('siblings'))
        label, confidence = net.predict(crop)
        if label == 'fondo' or confidence < min_confidence:
            continue
        cand = {k: v for k, v in cand.items() if k != 'siblings'}
        accepted.append({**cand, 'color': label, 'confianza': round(confidence, 3)})
    return accepted
