"""Logica pura (sin ROS) para varios cubos por color.

Cada plataforma (0.14 m) admite hasta `count` cubos de 0.06 m, uno junto a
otro. Los huecos ("slots") se reparten sobre un eje de la plataforma. Aqui solo
hay geometria y seleccion, para poder probarla con pytest.

Hipotesis validada en una escena de 5 cubos: el eje 'x' (radial) deja espacio al
gripper, porque su ancho (0.2 m) queda en la direccion lateral. Si el gripper
roza el cubo vecino se cambia con el parametro slot_axis.
"""

import math

PLATFORM_X = 0.62
SLOT_OFFSET = 0.035        # m del centro de la plataforma a cada hueco
SLOT_TOLERANCE = 0.045     # m para decir "este cubo esta en este hueco"
                           # (< 0.07, que es la separacion entre huecos)


# Si el hueco lejano queda a mas de esto de la base, esta al limite del alcance.
FAR_REACH_LIMIT = 0.70


def slot_positions(dest_y, axis='x', count=2, platform_x=PLATFORM_X,
                   offset=SLOT_OFFSET, far_first=None):
    """Lista de (x, y) de los huecos, en el orden en que se llenan.

    En el eje 'x' hay dos ordenes posibles (medido en Gazebo y con collision_check):
      * lejano primero: el segundo cubo cae en el hueco cercano y los dedos, que
        se inclinan hacia la base, se alejan del primero. Es el orden bueno...
      * cercano primero: ...salvo si el hueco lejano esta al limite del alcance
        (plataformas laterales, r ~ 0.69 m): ahi el hombro se queda corto ~1.5 cm,
        el cubo (5 mm de margen al borde) se cae. Entonces se llena el cercano
        primero, a costa de que el segundo cubo roce al primero.
    far_first=None decide solo por el alcance del hueco lejano.
    """
    if count < 1:
        raise ValueError('count debe ser >= 1')
    if count == 1:
        return [(platform_x, dest_y)]
    if axis not in ('x', 'y'):
        raise ValueError("axis debe ser 'x' o 'y'")
    span = offset * (count - 1)
    steps = [-span + 2 * offset * k for k in range(count)]
    if axis == 'y':
        return [(platform_x, dest_y + s) for s in steps]
    slots = [(platform_x + s, dest_y) for s in steps]          # cercano -> lejano
    if far_first is None:
        far_first = math.hypot(slots[-1][0], dest_y) <= FAR_REACH_LIMIT
    return list(reversed(slots)) if far_first else slots


def slot_index_at(slots, x, y, tolerance=SLOT_TOLERANCE):
    """Indice del hueco que contiene el punto, o None."""
    best, best_d = None, None
    for index, (sx, sy) in enumerate(slots):
        d = math.hypot(x - sx, y - sy)
        if d <= tolerance and (best_d is None or d < best_d):
            best, best_d = index, d
    return best


def occupied_slots(slots, points, tolerance=SLOT_TOLERANCE):
    """Conjunto de indices de huecos con algun punto detectado encima."""
    found = set()
    for x, y in points:
        index = slot_index_at(slots, x, y, tolerance)
        if index is not None:
            found.add(index)
    return found


def first_free_slot(slots, occupied):
    """Primer hueco libre (en orden de llenado) o None si esta llena."""
    for index in range(len(slots)):
        if index not in occupied:
            return index
    return None


PLATFORM_HALF = 0.07       # media plataforma (0.14 m)


def on_platform(slots, x, y, margin=0.01):
    """True si el punto cae sobre la plataforma (centro de los huecos +-0.08 m).

    El margen es chico a proposito: la zona de entrada llega a x = 0.52 y la
    plataforma empieza en x = 0.55.
    """
    cx = sum(s[0] for s in slots) / len(slots)
    cy = sum(s[1] for s in slots) / len(slots)
    half = PLATFORM_HALF + margin
    return abs(x - cx) <= half and abs(y - cy) <= half


def dedupe(items, min_dist=0.03):
    """Quita detecciones del mismo color a menos de min_dist (misma pieza vista dos veces).

    items: lista de dicts con 'color', 'x', 'y'. Conserva la primera.
    """
    kept = []
    for item in items:
        if any(k['color'] == item['color']
               and math.hypot(k['x'] - item['x'], k['y'] - item['y']) < min_dist
               for k in kept):
            continue
        kept.append(item)
    return kept


def pick_order(items, farthest_first=False):
    """Ordena candidatos.

    farthest_first=False (por defecto, validado en Gazebo): primero el cubo mas
    cercano a la base. Con True se recoge primero el mas lejano (el mas cercano a
    las plataformas). Asi, al depositar, no quedan cubos esperando junto a las
    plataformas por donde pasan los dedos (medido con collision_check).
    """
    sign = -1.0 if farthest_first else 1.0
    return sorted(items, key=lambda it: (sign * (it['x'] ** 2 + it['y'] ** 2), it['color']))
