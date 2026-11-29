import json
import os
import random

import cv2
import numpy as np
import pytest

from robx7_vision.classifier import MlpClassifier, hsv_classify, preprocess

TABLE = (59, 97, 140)                      # BGR de la mesa
PLATE = {'rojo': (107, 107, 217), 'verde': (107, 217, 107), 'azul': (217, 107, 107)}
CUBE = {'rojo': (0, 0, 255), 'verde': (0, 255, 0), 'azul': (255, 0, 0)}


def make_crop(cls, level, rng):
    base = np.full((48, 48, 3), TABLE, np.float32) * level
    if cls == 'fondo':
        if rng.random() < 0.5:
            color = rng.choice(list(PLATE))
            base[4:44, 4:44] = np.array(PLATE[color], np.float32) * level
    else:
        size = rng.randint(24, 30)
        x0 = 24 - size // 2 + rng.randint(-2, 2)
        y0 = 24 - size // 2 + rng.randint(-2, 2)
        base[y0:y0 + size, x0:x0 + size] = np.array(CUBE[cls], np.float32) * level
    base += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 2, base.shape)
    return np.clip(base, 0, 255).astype(np.uint8)


def make_dataset(root, scenes=80, seed=0):
    rng = random.Random(seed)
    for cls in ('rojo', 'verde', 'azul', 'fondo'):
        os.makedirs(os.path.join(root, 'crops', cls), exist_ok=True)
    with open(os.path.join(root, 'labels.jsonl'), 'w') as labels:
        for i in range(1, scenes + 1):
            level = rng.uniform(0.27, 1.0)
            stem = f'scene_{i:04d}'
            labels.write(json.dumps({'image': f'images/{stem}.png',
                                     'light': {'level': level}}) + '\n')
            classes = [rng.choice(['rojo', 'verde', 'azul']) for _ in range(3)] + ['fondo'] * 2
            for k, cls in enumerate(classes):
                cv2.imwrite(os.path.join(root, 'crops', cls, f'{stem}_{k}.png'),
                            make_crop(cls, level, rng))


def test_hsv_baseline_behaviour():
    rng = random.Random(1)
    for cls in ('rojo', 'verde', 'azul'):
        assert hsv_classify(make_crop(cls, 1.0, rng)) == cls
    for _ in range(10):
        assert hsv_classify(make_crop('fondo', 1.0, rng)) == 'fondo'
    # Limitacion conocida: con luz muy baja el rojo cae bajo V=80 y no se detecta.
    assert hsv_classify(make_crop('rojo', 0.27, rng)) == 'fondo'


def test_train_end_to_end(tmp_path):
    pytest.importorskip('sklearn')
    from robx7_vision.train_classifier import load_dataset, split_by_scene, train

    root = str(tmp_path / 'ds')
    make_dataset(root)
    items = load_dataset(root)
    tr, te = split_by_scene(items, 0.25, 0)
    assert not ({i[2] for i in tr} & {i[2] for i in te})      # sin fuga entre conjuntos

    report = train(root, seed=0, max_iter=150)
    assert report['ia_mlp']['accuracy'] >= 0.9
    assert 'medio (0.30-0.65)' in report['ia_mlp']['por_luz']
    for name in ('model.npz', 'report.json', 'report.md'):
        assert os.path.exists(os.path.join(root, 'model', name))

    net = MlpClassifier.load(os.path.join(root, 'model', 'model.npz'))
    cls, conf = net.predict(make_crop('azul', 0.8, random.Random(5)))
    assert cls == 'azul' and conf > 0.5


def test_numpy_forward_matches_sklearn():
    sklearn_nn = pytest.importorskip('sklearn.neural_network')
    rng = random.Random(2)
    classes = ['rojo', 'verde', 'azul', 'fondo']
    crops = [make_crop(classes[i % 4], 0.9, rng) for i in range(80)]
    x = np.array([preprocess(c) for c in crops])
    y = [classes[i % 4] for i in range(80)]
    model = sklearn_nn.MLPClassifier((16,), max_iter=60, random_state=0).fit(x, y)
    net = MlpClassifier.from_sklearn(model)
    ours = np.array([net.predict_proba(c) for c in crops])
    assert np.allclose(ours, model.predict_proba(x), atol=1e-4)


def test_model_rejects_wrong_input_size():
    with pytest.raises(ValueError):
        MlpClassifier([np.zeros((10, 4))], [np.zeros(4)], ['a', 'b', 'c', 'd'], size=24)


def test_stress_test_structure_and_hsv_degrades(tmp_path):
    pytest.importorskip('sklearn')
    from robx7_vision.train_classifier import STRESS, train

    root = str(tmp_path / 'ds')
    make_dataset(root)
    report = train(root, seed=0, max_iter=100)
    assert set(report['estres_sintetico']) == set(STRESS)
    dim = report['estres_sintetico']['brillo x0.25']
    assert dim['hsv_clasico'] < 0.9           # umbrales V fijos: falla con poca luz
    assert 'Prueba de estres' in open(os.path.join(root, 'model', 'report.md')).read()


# --- cubos vecinos en una plataforma (seed 22: la red no los verificaba) -------

def _frame_with_cubes(color, centers, size=24):
    frame = np.full((480, 640, 3), TABLE, np.uint8)
    frame[200:340, 300:440] = PLATE[color]                 # plataforma pastel
    for cx, cy in centers:
        half = size // 2
        frame[cy - half:cy + half, cx - half:cx + half] = CUBE[color]
    return frame


def test_one_cube_is_one_candidate():
    from robx7_vision.classifier import find_candidates
    found = find_candidates(_frame_with_cubes('rojo', [(370, 270)]))
    assert len(found) == 1
    assert abs(found[0]['center_x'] - 370) <= 1 and abs(found[0]['center_y'] - 270) <= 1


def test_two_adjacent_cubes_are_split_into_two_candidates():
    """Huecos a 0.07 m (28 px): sin separar saldria UN contorno de ~1300 px."""
    from robx7_vision.classifier import find_candidates
    frame = _frame_with_cubes('verde', [(370, 242), (370, 270)])
    found = find_candidates(frame)
    assert len(found) == 2
    ys = sorted(c['center_y'] for c in found)
    assert abs(ys[0] - 242) <= 2 and abs(ys[1] - 270) <= 2
    assert all(abs(c['center_x'] - 370) <= 2 for c in found)


def test_split_also_works_when_cubes_are_side_by_side():
    from robx7_vision.classifier import find_candidates
    found = find_candidates(_frame_with_cubes('azul', [(340, 270), (368, 270)]))
    xs = sorted(c['center_x'] for c in found)
    assert len(found) == 2 and abs(xs[0] - 340) <= 2 and abs(xs[1] - 368) <= 2


def test_candidates_from_mask_keeps_far_apart_cubes_separate():
    from robx7_vision.classifier import candidates_from_mask
    mask = np.zeros((480, 640), np.uint8)
    mask[100:124, 100:124] = 255
    mask[300:324, 400:424] = 255
    assert len(candidates_from_mask(mask)) == 2


def test_classifier_sees_one_cube_per_crop_when_blob_was_split():
    """La red recibe cada recorte sin el cubo vecino (nunca entreno con dos)."""
    from robx7_vision.classifier import classify_candidates

    class Spy:
        def __init__(self):
            self.crops = []

        def predict(self, crop):
            self.crops.append(crop.copy())
            return 'verde', 0.99

    frame = _frame_with_cubes('verde', [(370, 242), (370, 270)])
    spy = Spy()
    accepted = classify_candidates(frame, spy)
    assert len(accepted) == 2 and len(spy.crops) == 2
    assert all('siblings' not in a for a in accepted)
    for crop in spy.crops:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        saturated = int((hsv[:, :, 1] >= 180).sum())
        assert 400 <= saturated <= 700          # un solo cubo (~576 px), no dos
