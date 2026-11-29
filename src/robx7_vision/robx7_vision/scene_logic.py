"""Logica pura (sin ROS) para escenas aleatorias y etiquetado de imagenes.

Contiene:
    * proyeccion de la camara cenital (la misma que valida el detector),
    * muestreo de posiciones de cubos con separacion minima y alcanzabilidad,
    * muestreo de condiciones de iluminacion,
    * generacion de un mundo SDF con varios cubos por color,
    * SceneController: mueve cubos y luz en Gazebo con el CLI `ign`/`gz`.

Se separa de los nodos para poder probarla sin ROS ni Gazebo.
"""

import math
import re
import shutil
import subprocess
import time

COLORS = ('rojo', 'verde', 'azul')
BASE_NAMES = {'rojo': 'red_object', 'verde': 'green_object', 'azul': 'blue_object'}
WORLD_NAME = 'robx7_sorting_world'

# --- Camara (del SDF: pose 0.75 0 1.8, pitch 90 grados, fov 1.2, 640x480) ---
CAM_X, CAM_Y, CAM_Z = 0.75, 0.0, 1.8
IMG_W, IMG_H = 640, 480
FX = (IMG_W / 2.0) / math.tan(1.2 / 2.0)
CX, CY = IMG_W / 2.0, IMG_H / 2.0

# --- Escena ---
CUBE_SIZE = 0.06
TABLE_TOP = 0.575                  # 0.55 + 0.05/2
CUBE_Z = TABLE_TOP + CUBE_SIZE / 2.0 + 0.001
# Zona de entrada. x <= 0.46: con x = 0.52 los dedos rozan el borde de las
# plataformas (x = 0.55 a 0.69) al tomar el cubo (medido con collision_check). Con
# x = 0.50 un cubo quedaba a 2 cm de una plataforma y, tras un deposito, se fundia
# con el cubo colocado en un solo contorno (seed 21: el rojo no se veia).
ZONE = {'x': (0.34, 0.46), 'y': (-0.30, 0.30)}
# Separacion entre cubos, medida en el marco del gripper (que mira hacia el cubo
# desde la base): un vecino estorba si queda a menos de LATERAL_SEP en la direccion
# lateral Y a menos de RADIAL_SEP en la radial. Medido con collision_check: con el
# gripper abierto (0.2 m) hacen falta >= 0.15 m laterales; uno delante de otro
# (radial) no choca desde 0.10 m. En el eje y del mundo no basta con 0.16 porque
# en los bordes (|y| = 0.28) el gripper esta girado ~33 grados.
LATERAL_SEP = 0.16
RADIAL_SEP = 0.10
MIN_SEPARATION = 0.10              # distancia minima absoluta (cubos de 0.06 m)


def too_close(a, b):
    """True si los cubos a y b (dicts x, y) se estorban para el gripper de cualquiera."""
    dx, dy = b['x'] - a['x'], b['y'] - a['y']
    if math.hypot(dx, dy) < MIN_SEPARATION:
        return True
    for ref in (a, b):                      # el gripper puede ir a cualquiera de los dos
        th = math.atan2(ref['y'], ref['x'])
        radial = dx * math.cos(th) + dy * math.sin(th)
        lateral = -dx * math.sin(th) + dy * math.cos(th)
        if abs(lateral) < LATERAL_SEP and abs(radial) < RADIAL_SEP:
            return True
    return False
PARK_Z = CUBE_SIZE / 2.0           # cubos sin usar, fuera del campo de la camara
DESTINATIONS = {'rojo': (0.62, -0.22), 'verde': (0.62, 0.0), 'azul': (0.62, 0.22)}


def project(x, y, z):
    """Pixel (u, v) de un punto del mundo. Verificado contra el log real:
    verde en (0.618, 0.0, 0.61) -> (320, 292); azul con y>0 queda a la izquierda."""
    depth = CAM_Z - z
    u = CX - FX * (y - CAM_Y) / depth
    v = CY - FX * (x - CAM_X) / depth
    return u, v


def cube_bbox(x, y, yaw=0.0, z_center=CUBE_Z, size=CUBE_SIZE):
    """Caja (x0, y0, x1, y1) en pixeles que contiene al cubo (tapa y base)."""
    half = size / 2.0
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    us, vs = [], []
    for dz in (-half, half):
        for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half)):
            px = x + dx * cos_y - dy * sin_y
            py = y + dx * sin_y + dy * cos_y
            u, v = project(px, py, z_center + dz)
            us.append(u)
            vs.append(v)
    return min(us), min(vs), max(us), max(vs)


def bbox_inside_image(bbox, margin=4):
    x0, y0, x1, y1 = bbox
    return x0 >= margin and y0 >= margin and x1 <= IMG_W - margin and y1 <= IMG_H - margin


# ----------------------------------------------------------------------
# Muestreo
# ----------------------------------------------------------------------

def make_reach_check(z=CUBE_Z + 0.004):
    """Devuelve f(x, y) -> bool usando la misma IK y poses que sorter_node.

    Si robx7_control no esta disponible devuelve None (no se filtra).
    """
    try:
        from robx7_control.kinematics import inverse_kinematics_oriented
    except ImportError:
        return None

    def reachable(x, y):
        approach = inverse_kinematics_oriented(x, y, z + 0.09, 2.0)
        if approach is None:
            return False
        return inverse_kinematics_oriented(x, y, z, 2.1, seed=approach) is not None

    return reachable


def random_colors(rng, n_min=3, n_max=6, per_color_max=2):
    """Lista de colores para una escena (entre n_min y n_max cubos)."""
    pool = [color for color in COLORS for _ in range(per_color_max)]
    n_max = min(n_max, len(pool))
    n_min = min(n_min, n_max)
    count = rng.randint(n_min, n_max)
    rng.shuffle(pool)
    return sorted(pool[:count], key=COLORS.index)


def assign_names(colors):
    """Asigna el nombre del modelo de Gazebo a cada color de la lista."""
    seen = {color: 0 for color in COLORS}
    names = []
    for color in colors:
        seen[color] += 1
        base = BASE_NAMES[color]
        names.append(base if seen[color] == 1 else f'{base}_{seen[color]}')
    return names


def sample_scene(rng, colors, zone=None, min_sep=MIN_SEPARATION,
                 reachable=None, yaw_max_deg=0.0, max_tries=2000):
    """Posiciones aleatorias para los cubos de `colors`.

    reachable: funcion (x, y) -> bool para descartar puntos fuera del alcance.
    yaw_max_deg: giro maximo del cubo. El gripper no puede girar la muneca,
        asi que para el sorter conviene un valor pequeno; para el dataset, 45.
    """
    zone = zone or ZONE
    placed = []
    for color, name in zip(colors, assign_names(colors)):
        for _ in range(max_tries):
            x = rng.uniform(*zone['x'])
            y = rng.uniform(*zone['y'])
            if reachable is not None and not reachable(x, y):
                continue
            if any(too_close({'x': x, 'y': y}, o) for o in placed):
                continue
            if not bbox_inside_image(cube_bbox(x, y)):
                continue
            yaw = math.radians(rng.uniform(-yaw_max_deg, yaw_max_deg))
            placed.append({'color': color, 'name': name, 'x': x, 'y': y, 'yaw': yaw})
            break
        else:
            raise RuntimeError(
                f'No se pudo ubicar el cubo {name} con separacion {min_sep} m.'
            )
    return placed


def sample_scene_retry(rng, colors, attempts=80, **kwargs):
    """sample_scene con reintentos: un acomodo apretado puede fallar al azar."""
    for _ in range(attempts):
        try:
            return sample_scene(rng, colors, **kwargs)
        except RuntimeError:
            continue
    raise RuntimeError(f'No se pudo acomodar la escena tras {attempts} intentos.')


def sample_light(rng, min_intensity=0.05, max_intensity=1.0, tint=0.08, tilt=0.3):
    """Iluminacion aleatoria: intensidad, tinte y direccion de la luz solar."""
    level = rng.uniform(min_intensity, max_intensity)
    return {
        'diffuse': tuple(
            max(0.0, min(1.0, level + rng.uniform(-tint, tint))) for _ in range(3)
        ),
        'direction': (rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), -1.0),
        'level': level,
    }


def parked_pose(index):
    """Posicion de reserva fuera del campo de vision de la camara."""
    return 3.5 + 0.2 * index, 3.0, PARK_Z


# ----------------------------------------------------------------------
# Mundo con varios cubos por color
# ----------------------------------------------------------------------

def generate_world(sdf_text, per_color=2):
    """Clona los cubos del mundo base hasta tener `per_color` de cada color.

    Los clones quedan aparcados fuera de la mesa; SceneController los mueve.
    """
    out = sdf_text
    extra = []
    for color in COLORS:
        base = BASE_NAMES[color]
        match = re.search(
            rf'[ \t]*<model name="{base}">.*?</model>\n?', sdf_text, re.S
        )
        if match is None:
            raise ValueError(f'El mundo no contiene el modelo {base}.')
        block = match.group(0)
        for number in range(2, per_color + 1):
            x, y, z = parked_pose(len(extra))
            clone = block.replace(f'name="{base}"', f'name="{base}_{number}"', 1)
            clone, count = re.subn(
                r'<pose>[^<]*</pose>', f'<pose>{x} {y} {z} 0 0 0</pose>', clone, count=1
            )
            if count != 1:
                raise ValueError(f'El modelo {base} no tiene <pose>.')
            extra.append(clone)
    if extra:
        index = out.rindex('</world>')
        out = out[:index] + '\n    <!-- Cubos extra (generate_world) -->\n' + ''.join(extra) + out[index:]
    return out


# ----------------------------------------------------------------------
# Control de Gazebo por CLI
# ----------------------------------------------------------------------

def default_runner(cmd, timeout=20.0):
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 1, 'el comando excedio el tiempo limite'
    return result.returncode, (result.stdout + result.stderr).strip()


def find_gz_cli():
    """Gazebo Fortress usa `ign`; versiones nuevas usan `gz`."""
    for cli in ('ign', 'gz'):
        if shutil.which(cli):
            return cli
    return None


class SceneController:
    """Mueve cubos y luz en Gazebo mediante `ign service`."""

    def __init__(self, world=WORLD_NAME, runner=default_runner, cli=None,
                 timeout_ms=8000, retries=3, retry_wait=0.3):
        self.retries = retries
        self.retry_wait = retry_wait
        self.world = world
        self.runner = runner
        self.cli = cli or find_gz_cli() or 'ign'
        self.timeout_ms = timeout_ms

    def _call(self, service, reqtype, request):
        cmd = [
            self.cli, 'service', '-s', f'/world/{self.world}/{service}',
            '--reqtype', reqtype, '--reptype', 'ignition.msgs.Boolean',
            '--timeout', str(self.timeout_ms), '--req', request,
        ]
        # Gazebo bajo carga (camaras renderizando) a veces tarda mas que el
        # tiempo del servicio: se reintenta antes de dar la llamada por fallida.
        ok, output = False, ''
        for attempt in range(max(1, self.retries)):
            code, output = self.runner(cmd)
            ok = code == 0 and 'true' in output.lower()
            if ok:
                break
            if attempt + 1 < self.retries:
                time.sleep(self.retry_wait)
        return ok, output

    def set_pose(self, name, x, y, z, yaw=0.0):
        request = (
            f'name: "{name}" '
            f'position {{x: {x:.5f} y: {y:.5f} z: {z:.5f}}} '
            f'orientation {{x: 0 y: 0 z: {math.sin(yaw / 2):.6f} w: {math.cos(yaw / 2):.6f}}}'
        )
        return self._call('set_pose', 'ignition.msgs.Pose', request)

    def set_light(self, light, name='sun'):
        r, g, b = light['diffuse']
        dx, dy, dz = light['direction']
        # intensity es OBLIGATORIO: light_config reemplaza todos los campos y
        # un intensity omitido llega como 0, lo que apaga el sol (comprobado en
        # Gazebo Fortress: sin el campo el brillo de la camara cae de 166 a 74).
        request = (
            f'name: "{name}" type: DIRECTIONAL cast_shadows: true '
            f'specular {{r: 0.2 g: 0.2 b: 0.2 a: 1}} intensity: 1 '
            f'diffuse {{r: {r:.3f} g: {g:.3f} b: {b:.3f} a: 1}} '
            f'direction {{x: {dx:.3f} y: {dy:.3f} z: {dz:.3f}}}'
        )
        return self._call('light_config', 'ignition.msgs.Light', request)

    def apply_scene(self, objects, all_names):
        """Coloca los cubos de la escena y aparca el resto. Devuelve los fallos."""
        failures = []
        used = set()
        for obj in objects:
            ok, out = self.set_pose(obj['name'], obj['x'], obj['y'], CUBE_Z, obj['yaw'])
            used.add(obj['name'])
            if not ok:
                failures.append((obj['name'], out))
        for index, name in enumerate(n for n in all_names if n not in used):
            ok, out = self.set_pose(name, *parked_pose(index))
            if not ok:
                failures.append((name, out))
        return failures


def all_cube_names(per_color):
    names = []
    for color in COLORS:
        names += assign_names([color] * per_color)
    return names


# ----------------------------------------------------------------------
# CLI: generate_world
# ----------------------------------------------------------------------

def main_generate_world(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Genera un mundo con varios cubos por color.')
    parser.add_argument('--src', help='mundo base (por defecto el de robx7_bringup)')
    parser.add_argument('--out', required=True, help='archivo SDF de salida')
    parser.add_argument('--per-color', type=int, default=2)
    args = parser.parse_args(argv)

    src = args.src
    if src is None:
        from ament_index_python.packages import get_package_share_directory
        src = get_package_share_directory('robx7_bringup') + '/worlds/robx7_sorting_world.sdf'
    with open(src, encoding='utf-8') as handle:
        text = handle.read()
    with open(args.out, 'w', encoding='utf-8') as handle:
        handle.write(generate_world(text, args.per_color))
    print(f'Mundo con {args.per_color} cubos por color guardado en {args.out}')
    return 0
