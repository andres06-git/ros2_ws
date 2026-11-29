#!/usr/bin/env python3
"""Entrena el clasificador (MLP) con el dataset sintetico y lo compara con HSV.

Uso:
    ros2 run robx7_vision train_classifier --dataset ~/robx7_dataset

Genera en <dataset>/model/:
    model.npz      pesos de la red (los usa el nodo de percepcion)
    report.json    resultados completos
    report.md      resumen legible para el reporte

Reglas para que la comparacion sea honesta:
    * La particion entrena/prueba es por ESCENA, no por recorte: los recortes
      de una misma escena no se reparten entre los dos conjuntos.
    * Ambos metodos se evaluan sobre los mismos recortes de prueba, y el
      metodo clasico usa las mismas reglas del detector (rangos HSV y filtro
      de area), sin ajustes para esta prueba.
    * Se reporta exactitud global, por clase, por nivel de luz, tiempo por
      recorte y los casos de falla de cada metodo.
    * Alcance: clasifica recortes ya localizados. No mide la deteccion
      (encontrar los cubos en la imagen completa).
"""

import argparse
import glob
import json
import os
import random
import time

import cv2
import numpy as np

from robx7_vision.classifier import (
    CLASSES, INPUT_SIZE, MlpClassifier, hsv_classify, preprocess)

# Nivel = factor de diffuse del sol (0.8 es el valor original del mundo).
LIGHT_BINS = (('oscuro (<0.30)', 0.0, 0.30),
              ('medio (0.30-0.65)', 0.30, 0.65),
              ('claro (>=0.65)', 0.65, 9.0))


def scene_of(path):
    name = os.path.basename(path)
    return name.rsplit('_', 1)[0]            # scene_0012_3.png -> scene_0012


def load_dataset(dataset_dir):
    """Devuelve lista de (ruta, clase, escena, nivel de luz o None)."""
    levels = {}
    labels = os.path.join(dataset_dir, 'labels.jsonl')
    if os.path.exists(labels):
        with open(labels, encoding='utf-8') as handle:
            for line in handle:
                record = json.loads(line)
                stem = os.path.splitext(os.path.basename(record['image']))[0]
                light = record.get('light')
                levels[stem] = light['level'] if light else None
    items = []
    for cls in CLASSES:
        for path in sorted(glob.glob(os.path.join(dataset_dir, 'crops', cls, '*.png'))):
            scene = scene_of(path)
            items.append((path, cls, scene, levels.get(scene)))
    return items


def split_by_scene(items, test_fraction, seed):
    scenes = sorted({it[2] for it in items})
    random.Random(seed).shuffle(scenes)
    n_test = max(1, int(round(len(scenes) * test_fraction)))
    test_scenes = set(scenes[:n_test])
    train = [it for it in items if it[2] not in test_scenes]
    test = [it for it in items if it[2] in test_scenes]
    return train, test


def augment(crop, rng):
    """Variaciones de brillo, color, desplazamiento y ruido."""
    img = crop.astype(np.float32)
    img *= rng.uniform(0.6, 1.25)                              # brillo
    img *= np.array([rng.uniform(0.92, 1.08) for _ in range(3)], np.float32)
    shift = np.float32([[1, 0, rng.randint(-3, 3)], [0, 1, rng.randint(-3, 3)]])
    img = cv2.warpAffine(img, shift, (img.shape[1], img.shape[0]),
                         borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        img = img[:, ::-1]
    if rng.random() < 0.5:
        img = img[::-1, :]
    img += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(0, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _scale(img, k):
    return np.clip(img.astype(np.float32) * k, 0, 255).astype(np.uint8)


def _noise(img, sigma, seed=0):
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _wash(img, amount):
    """Mezcla con gris: simula neblina/sobreexposicion (baja la saturacion)."""
    gray = np.full_like(img, 128)
    return cv2.addWeighted(img, 1.0 - amount, gray, amount, 0)


def _tint(img, bgr):
    return np.clip(img.astype(np.float32) * np.array(bgr, np.float32), 0, 255).astype(np.uint8)


# Degradaciones SINTETICAS aplicadas a los recortes de prueba. El entrenamiento
# uso brillo x0.6-1.25 y ruido hasta 5; lo demas queda fuera de lo visto.
STRESS = {
    'brillo x0.50': lambda im: _scale(im, 0.50),
    'brillo x0.35': lambda im: _scale(im, 0.35),
    'brillo x0.25': lambda im: _scale(im, 0.25),
    'brillo x0.15': lambda im: _scale(im, 0.15),
    'ruido s=15': lambda im: _noise(im, 15),
    'ruido s=30': lambda im: _noise(im, 30),
    'desenfoque 5x5': lambda im: cv2.blur(im, (5, 5)),
    'tinte calido': lambda im: _tint(im, (0.6, 0.8, 1.0)),
    'tinte frio': lambda im: _tint(im, (1.0, 0.8, 0.6)),
    'neblina 40 %': lambda im: _wash(im, 0.40),
    'neblina 60 %': lambda im: _wash(im, 0.60),
    'brillo x0.35 + ruido s=15': lambda im: _noise(_scale(im, 0.35), 15),
}


def stress_test(net, crops, truth):
    result = {}
    for name, fn in STRESS.items():
        changed = [fn(c) for c in crops]
        row = {}
        for label, predict in (('ia_mlp', lambda c: net.predict(c)[0]), ('hsv_clasico', hsv_classify)):
            pred = [predict(c) for c in changed]
            row[label] = sum(t == p for t, p in zip(truth, pred)) / len(truth)
        result[name] = row
    return result


def read(path):
    img = cv2.imread(path)
    if img is None:
        raise IOError(f'No se pudo leer {path}')
    return img


def metrics(truth, pred):
    n = len(truth)
    correct = sum(t == p for t, p in zip(truth, pred))
    matrix = {t: {p: 0 for p in CLASSES} for t in CLASSES}
    for t, p in zip(truth, pred):
        matrix[t][p] += 1
    per_class = {}
    for cls in CLASSES:
        total = sum(matrix[cls].values())
        per_class[cls] = {
            'n': total,
            'recall': matrix[cls][cls] / total if total else None,
        }
    return {'n': n, 'accuracy': correct / n if n else None,
            'por_clase': per_class, 'matriz_confusion': matrix}


def by_light(test, truth, pred):
    result = {}
    for label, low, high in LIGHT_BINS:
        idx = [i for i, it in enumerate(test) if it[3] is not None and low <= it[3] < high]
        if idx:
            ok = sum(truth[i] == pred[i] for i in idx)
            result[label] = {'n': len(idx), 'accuracy': ok / len(idx)}
    unknown = [i for i, it in enumerate(test) if it[3] is None]
    if unknown:
        ok = sum(truth[i] == pred[i] for i in unknown)
        result['sin dato de luz'] = {'n': len(unknown), 'accuracy': ok / len(unknown)}
    return result


def train(dataset_dir, out_dir=None, test_fraction=0.25, seed=0,
          hidden=(64, 32), augment_copies=3, max_iter=300, size=INPUT_SIZE):
    from sklearn.neural_network import MLPClassifier

    out_dir = out_dir or os.path.join(dataset_dir, 'model')
    os.makedirs(out_dir, exist_ok=True)

    items = load_dataset(dataset_dir)
    if not items:
        raise SystemExit(f'No hay recortes en {dataset_dir}/crops')
    train_items, test_items = split_by_scene(items, test_fraction, seed)
    if not train_items or not test_items:
        raise SystemExit('Pocas escenas para separar entrenamiento y prueba.')

    rng = random.Random(seed)
    xs, ys = [], []
    for path, cls, _, _ in train_items:
        crop = read(path)
        xs.append(preprocess(crop, size))
        ys.append(cls)
        for _ in range(augment_copies):
            xs.append(preprocess(augment(crop, rng), size))
            ys.append(cls)

    model = MLPClassifier(hidden_layer_sizes=tuple(hidden), activation='relu',
                          max_iter=max_iter, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=15,
                          random_state=seed)
    start = time.time()
    model.fit(np.array(xs, np.float32), ys)
    train_seconds = time.time() - start

    net = MlpClassifier.from_sklearn(model, size)
    net.save(os.path.join(out_dir, 'model.npz'))
    net = MlpClassifier.load(os.path.join(out_dir, 'model.npz'))   # lo que usara el nodo

    crops = [read(it[0]) for it in test_items]
    truth = [it[1] for it in test_items]

    t0 = time.perf_counter()
    pred_ai = [net.predict(c)[0] for c in crops]
    ms_ai = (time.perf_counter() - t0) / len(crops) * 1000.0
    t0 = time.perf_counter()
    pred_hsv = [hsv_classify(c) for c in crops]
    ms_hsv = (time.perf_counter() - t0) / len(crops) * 1000.0

    stress = stress_test(net, crops, truth)

    def failures(pred):
        return [{'archivo': os.path.relpath(it[0], dataset_dir), 'real': t, 'predicho': p,
                 'luz': it[3]}
                for it, t, p in zip(test_items, truth, pred) if t != p][:40]

    report = {
        'dataset': dataset_dir,
        'recortes': {'total': len(items), 'entrenamiento': len(train_items),
                     'prueba': len(test_items),
                     'escenas_prueba': len({it[2] for it in test_items})},
        'configuracion': {'oculta': list(hidden), 'tam_entrada': size,
                          'copias_aumentadas': augment_copies, 'semilla': seed,
                          'segundos_entrenamiento': round(train_seconds, 1)},
        'ia_mlp': {**metrics(truth, pred_ai), 'por_luz': by_light(test_items, truth, pred_ai),
                   'ms_por_recorte': round(ms_ai, 4), 'fallas': failures(pred_ai)},
        'estres_sintetico': stress,
        'hsv_clasico': {**metrics(truth, pred_hsv),
                        'por_luz': by_light(test_items, truth, pred_hsv),
                        'ms_por_recorte': round(ms_hsv, 4), 'fallas': failures(pred_hsv)},
    }
    with open(os.path.join(out_dir, 'report.json'), 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, 'report.md'), 'w', encoding='utf-8') as handle:
        handle.write(markdown(report))
    return report


def markdown(report):
    def pct(v):
        return 'n/d' if v is None else f'{v * 100:.1f} %'

    ia, hsv = report['ia_mlp'], report['hsv_clasico']
    rec = report['recortes']
    lines = [
        '# Comparacion: red neuronal (MLP) vs HSV clasico', '',
        f'Recortes: {rec["entrenamiento"]} entrenamiento / {rec["prueba"]} prueba '
        f'({rec["escenas_prueba"]} escenas de prueba, separadas por escena).', '',
        '| Metodo | Exactitud | ms por recorte |', '|---|---|---|',
        f'| MLP | {pct(ia["accuracy"])} | {ia["ms_por_recorte"]} |',
        f'| HSV | {pct(hsv["accuracy"])} | {hsv["ms_por_recorte"]} |', '',
        '## Exactitud por nivel de luz', '', '| Luz | n | MLP | HSV |', '|---|---|---|---|']
    for label in ia['por_luz']:
        a, h = ia['por_luz'][label], hsv['por_luz'].get(label, {})
        lines.append(f'| {label} | {a["n"]} | {pct(a["accuracy"])} | {pct(h.get("accuracy"))} |')
    lines += ['', '## Recall por clase', '', '| Clase | n | MLP | HSV |', '|---|---|---|---|']
    for cls in CLASSES:
        lines.append(f'| {cls} | {ia["por_clase"][cls]["n"]} | '
                     f'{pct(ia["por_clase"][cls]["recall"])} | '
                     f'{pct(hsv["por_clase"][cls]["recall"])} |')
    if report.get('estres_sintetico'):
        lines += ['', '## Prueba de estres (degradaciones sinteticas de los recortes de prueba)', '',
                  '| Degradacion | MLP | HSV |', '|---|---|---|']
        for name, row in report['estres_sintetico'].items():
            lines.append(f'| {name} | {pct(row["ia_mlp"])} | {pct(row["hsv_clasico"])} |')
        lines += ['', 'El entrenamiento uso brillo x0.6-1.25 y ruido ligero; el resto de las '
                  'degradaciones queda fuera de lo visto. No son condiciones reales de Gazebo.']
    lines += ['', f'Fallas registradas: MLP {len(ia["fallas"])}, HSV {len(hsv["fallas"])} '
              '(detalle en report.json).', '',
              'Alcance: clasificacion de recortes ya localizados; no mide la deteccion.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--out')
    parser.add_argument('--test-fraction', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden', default='64,32', help='capas ocultas, ej. 64,32')
    parser.add_argument('--augment', type=int, default=3, help='copias aumentadas por recorte')
    args = parser.parse_args(argv)
    report = train(os.path.expanduser(args.dataset), args.out, args.test_fraction, args.seed,
                   tuple(int(v) for v in args.hidden.split(',')), args.augment)
    print(markdown(report))
    print(f'Modelo y reportes en: {args.out or os.path.join(args.dataset, "model")}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
