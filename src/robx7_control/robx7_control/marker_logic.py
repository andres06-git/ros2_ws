"""Logica pura (sin ROS) de los marcadores de RViz del robx7.

Se separa del nodo para poder probarla con pytest sin necesidad de ROS 2.
"""

import json
import math

# Colores de los marcadores (RGB, 0-1) y bloque de ids reservado por clase.
CLASS_RGB = {
    'rojo': (1.0, 0.1, 0.1),
    'verde': (0.1, 0.9, 0.1),
    'azul': (0.2, 0.3, 1.0),
}
CLASS_ID_BASE = {'rojo': 0, 'verde': 10, 'azul': 20}
MAX_PER_CLASS = 10

DEFAULT_STATE = {'state': 'HOME', 'color': None, 'ok': [], 'failed': []}


def parse_detections(text, frame='base_link'):
    """Convierte el JSON de /vision/detections en una lista limpia.

    Devuelve dicts con color, x, y, z y marker_id. Ignora entradas invalidas,
    de otro marco o de colores desconocidos.
    """
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(data, list):
        return []

    count = {color: 0 for color in CLASS_ID_BASE}
    result = []
    for item in data:
        if not isinstance(item, dict):
            continue
        color = str(item.get('color', '')).lower()
        if color not in CLASS_ID_BASE or item.get('frame_id') != frame:
            continue
        try:
            x = float(item['world_x'])
            y = float(item['world_y'])
            z = float(item['world_z'])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x, y, z)):
            continue
        if count[color] >= MAX_PER_CLASS:
            continue
        result.append({
            'color': color, 'x': x, 'y': y, 'z': z,
            'marker_id': CLASS_ID_BASE[color] + count[color],
        })
        count[color] += 1
    return result


def parse_state(text):
    """Convierte el JSON de /fsm/state. Devuelve None si es invalido."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get('state'), str):
        return None
    info = dict(DEFAULT_STATE)
    info['state'] = data['state']
    color = data.get('color')
    info['color'] = color if isinstance(color, str) else None
    for key in ('ok', 'failed'):
        value = data.get(key)
        info[key] = [str(v) for v in value] if isinstance(value, list) else []
    return info


def state_text(info):
    """Texto multilinea que se muestra en RViz."""
    return (
        f'FSM: {info["state"]}\n'
        f'Objeto: {info["color"] or "-"}\n'
        f'Listos: {len(info["ok"])}   Fallidos: {len(info["failed"])}'
    )


def state_rgb(state):
    """Color del texto segun el estado: verde en FIN, rojo en RECUPERACION."""
    if state == 'FIN':
        return (0.2, 1.0, 0.2)
    if state == 'RECUPERACIÓN':
        return (1.0, 0.3, 0.3)
    return (1.0, 1.0, 1.0)