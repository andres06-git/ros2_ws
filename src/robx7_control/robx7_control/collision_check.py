"""Verificador geometrico de colisiones de las trayectorias del sorter.

IMPORTANTE (alcance honesto): esto NO es planificacion libre de colisiones. El
sorter genera sus trayectorias sin consultar obstaculos. Este modulo toma las
mismas secuencias que el sorter genera y revisa DESPUES, con la geometria del
URDF/SDF, si algun punto interpolado de la trayectoria penetra la mesa, las
plataformas, otros cubos o el propio brazo.

Modelo (todo con cajas orientadas, OBB):
  * eslabones cilindricos -> caja circunscrita (2r x 2r x L): CONSERVADORA,
    puede marcar hasta ~2 cm de falsa colision en las esquinas.
  * gripper y dedos -> cajas exactas del Xacro.
  * cubo agarrado -> caja de 0.06 rigida respecto al gripper (suposicion).
  * cubos de la mesa -> caja de 0.085 (peor caso de orientacion, yaw 45 deg).
Se interpola en espacio articular entre pasos (como el controlador).

Resultado por pareja de formas: holgura firmada en metros (negativa =
penetracion). Se considera colision si la penetracion supera CONTACT_TOL.
"""

import itertools
import math

import numpy as np

CONTACT_TOL = 0.002     # m de penetracion tolerada (contacto de reposo)

# --- Geometria del Xacro (robx7_arm.xacro / robx7_gripper.xacro) ------------
BASE_H, FIRST_L, SECOND_L, THIRD_L, FOURTH_L = 0.1, 0.1, 0.4, 0.3, 0.18
BASE_BOX = (0.3, 0.3, 0.1)
R_FIRST, R_SECOND, R_THIRD, R_FOURTH = 0.05, 0.05, 0.05, 0.045
GRIP_BASE = (0.05, 0.2, 0.1)
FINGER = (0.15, 0.08, 0.03)
FINGER_Y = 0.2 / 2 - 0.03 / 2          # 0.085
CUBE = 0.06
CUBE_Q_HELD = 0.04                      # apertura de cada dedo al sujetar el cubo

# --- Mundo (robx7_sorting_world.sdf) ----------------------------------------
TABLE_TOP = 0.575
PLATFORM_TOP = 0.59


def rot_rpy(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                              math.sin(pitch), math.cos(yaw), math.sin(yaw))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def tf(xyz=(0, 0, 0), rpy=(0, 0, 0), rz=0.0, tz=0.0):
    """Transformada homogenea: traslacion xyz, rotacion rpy, giro rz y traslacion tz locales."""
    t = np.eye(4)
    t[:3, :3] = rot_rpy(*rpy) @ rot_rpy(0, 0, rz)
    t[:3, 3] = xyz
    if tz:
        t = t @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, tz], [0, 0, 0, 1.0]])
    return t


class Box:
    """Caja orientada: centro, matriz de rotacion 3x3 y semi-extensiones."""

    def __init__(self, name, center, rot, half, group=''):
        self.name = name
        self.c = np.asarray(center, float)
        self.R = np.asarray(rot, float)
        self.h = np.asarray(half, float)
        self.group = group
        self.radius = float(np.linalg.norm(self.h))

    def inflated(self, m):
        return Box(self.name, self.c, self.R, np.maximum(self.h + m, 1e-4), self.group)


def aabb(name, center, size, group='mundo'):
    return Box(name, center, np.eye(3), np.asarray(size) / 2.0, group)


def overlap(a, b):
    """Prueba SAT de 15 ejes entre dos cajas orientadas."""
    d = b.c - a.c
    axes = list(a.R.T) + list(b.R.T)
    for i in range(3):
        for j in range(3):
            c = np.cross(a.R[:, i], b.R[:, j])
            n = np.linalg.norm(c)
            if n > 1e-9:
                axes.append(c / n)
    for ax in axes:
        ra = np.sum(a.h * np.abs(a.R.T @ ax))
        rb = np.sum(b.h * np.abs(b.R.T @ ax))
        if abs(d @ ax) > ra + rb:
            return False
    return True


def signed_gap(a, b, lo=-0.06, hi=0.03):
    """Holgura firmada aproximada: >0 separacion, <0 penetracion (m)."""
    if np.linalg.norm(b.c - a.c) > a.radius + b.radius + hi:
        return hi
    if not overlap(a.inflated(hi), b):
        return hi
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if overlap(a.inflated(mid), b):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# --- Brazo ---------------------------------------------------------------
def arm_frames(q, finger_q=0.0):
    """Transformadas de cada eslabon y de gripper_base / dedos."""
    q1, q2, q3, q4 = q
    base = np.eye(4)
    first = base @ tf((0, 0, BASE_H), rz=q1)
    second = first @ tf((0, 0, FIRST_L), (-math.pi / 2, -math.pi / 2, 0), rz=q2)
    third = second @ tf((SECOND_L, 0, 0), rz=q3)
    fourth = third @ tf((THIRD_L, 0, 0), rz=q4)
    gbase = fourth @ tf((FOURTH_L, 0, 0), (math.pi / 2, 0, 0))
    left = gbase @ tf((GRIP_BASE[0] / 2, FINGER_Y, 0), (math.pi / 2, 0, 0), tz=finger_q)
    right = gbase @ tf((GRIP_BASE[0] / 2, -FINGER_Y, 0), (math.pi / 2, 0, 0), tz=-finger_q)
    return {'base': base, 'first': first, 'second': second, 'third': third,
            'fourth': fourth, 'gbase': gbase, 'left': left, 'right': right}


def tool_point(q):
    """Punto medio de las puntas de los dedos (mismo que kinematics.py)."""
    gb = arm_frames(q)['gbase']
    return (gb @ np.array([GRIP_BASE[0] / 2 + FINGER[0], 0, 0, 1.0]))[:3]


def _local_box(name, frame, offset_xyz, size, group, offset_rot=None):
    c = (frame @ np.array([*offset_xyz, 1.0]))[:3]
    rot = frame[:3, :3] if offset_rot is None else frame[:3, :3] @ offset_rot
    return Box(name, c, rot, np.asarray(size) / 2.0, group)


def arm_boxes(q, finger_q=0.0, holding=False, rigid_cube=False, lift=0.0):
    f = arm_frames(q, finger_q)
    cyl_rot = rot_rpy(0, math.pi / 2, 0)      # eje del cilindro a lo largo de x local
    boxes = [
        _local_box('base', f['base'], (0, 0, BASE_H / 2), BASE_BOX, 'brazo'),
        _local_box('eslabon1', f['first'], (0, 0, FIRST_L / 2),
                   (2 * R_FIRST, 2 * R_FIRST, FIRST_L), 'brazo'),
        _local_box('eslabon2', f['second'], (SECOND_L / 2, 0, 0),
                   (2 * R_SECOND, 2 * R_SECOND, SECOND_L), 'brazo', cyl_rot),
        _local_box('eslabon3', f['third'], (THIRD_L / 2, 0, 0),
                   (2 * R_THIRD, 2 * R_THIRD, THIRD_L), 'brazo', cyl_rot),
        _local_box('eslabon4', f['fourth'], (FOURTH_L / 2, 0, 0),
                   (2 * R_FOURTH, 2 * R_FOURTH, FOURTH_L), 'brazo', cyl_rot),
        _local_box('gripper_base', f['gbase'], (0, 0, 0), GRIP_BASE, 'gripper'),
        _local_box('dedo_izq', f['left'], (FINGER[0] / 2, 0, 0), FINGER, 'gripper'),
        _local_box('dedo_der', f['right'], (FINGER[0] / 2, 0, 0), FINGER, 'gripper'),
    ]
    if holding:
        # El sorter pone el centro del cubo en el punto medio de las puntas
        # (place_pose z=0.62 -> base del cubo a 0.59 = cara de la plataforma).
        if rigid_cube:
            # Mas conservador: el cubo gira con la herramienta (inclinado ~30 deg).
            boxes.append(_local_box(
                'cubo_agarrado', f['gbase'],
                (GRIP_BASE[0] / 2 + FINGER[0], 0, 0), (CUBE, CUBE, CUBE), 'carga'))
        else:
            # Los dedos sujetan las caras laterales: girar la herramienta alrededor
            # del eje lateral no cambia esas caras, y el cubo (que estaba plano
            # sobre la mesa) sigue plano; solo se traslada con el punto herramienta.
            tip = (f['gbase'] @ np.array([GRIP_BASE[0] / 2 + FINGER[0], 0, 0, 1.0]))[:3]
            tip = tip - np.array([0.0, 0.0, lift])    # el cubo cuelga `lift` mas abajo
            boxes.append(Box('cubo_agarrado', tip, rot_rpy(0, 0, q[0]),
                             (CUBE / 2,) * 3, 'carga'))
    return boxes


# pares adyacentes o fijos entre si: no se comprueban
SELF_SKIP = {
    frozenset(p) for p in [
        ('base', 'eslabon1'), ('eslabon1', 'eslabon2'), ('eslabon2', 'eslabon3'),
        ('eslabon3', 'eslabon4'), ('eslabon4', 'gripper_base'),
        ('gripper_base', 'dedo_izq'), ('gripper_base', 'dedo_der'),
        ('dedo_izq', 'dedo_der'), ('gripper_base', 'cubo_agarrado'),
        ('dedo_izq', 'cubo_agarrado'), ('dedo_der', 'cubo_agarrado'),
        ('eslabon4', 'dedo_izq'), ('eslabon4', 'dedo_der'),
        ('eslabon4', 'cubo_agarrado'),
    ]
}


# --- Mundo ---------------------------------------------------------------
def placed_cube_box(name, x, y, z, yaw):
    """Cubo ya depositado: 0.06 girado como quedo el gripper al soltarlo."""
    return Box(name, (x, y, z), rot_rpy(0, 0, yaw), (CUBE / 2,) * 3, 'cubo')


def world_boxes(cubes=(), platforms_y=(-0.22, 0.0, 0.22), extra=(), cube_yaw_deg=45.0):
    """Obstaculos fijos + cubos sobre la mesa/plataformas (lista de (x, y, z))."""
    boxes = [aabb('mesa', (0.75, 0.0, 0.55), (1.0, 0.8, 0.05)),
             aabb('suelo', (0.0, 0.0, -0.05), (20, 20, 0.1))]
    for sx, sy in itertools.product((-0.43, 0.43), (-0.33, 0.33)):
        boxes.append(aabb('pata_mesa', (0.75 + sx, sy, 0.275), (0.06, 0.06, 0.55)))
    for i, y in enumerate(platforms_y):
        boxes.append(aabb(f'plataforma_{i + 1}', (0.62, y, 0.5825), (0.14, 0.14, 0.015)))
    # Lado de la caja que envuelve al cubo girado hasta cube_yaw_deg (45 = peor caso).
    a = math.radians(min(abs(cube_yaw_deg), 45.0))
    side = CUBE * (math.cos(a) + math.sin(a))
    for k, (x, y, z) in enumerate(cubes):
        boxes.append(aabb(f'cubo_mesa_{k + 1}', (x, y, z), (side, side, CUBE), 'cubo'))
    boxes.extend(extra)
    return boxes


# --- Revision de una secuencia -----------------------------------------------
def check_sequence(sequence, obstacles, home=(0, 0, 0, 0), samples=6,
                   contact_tol=CONTACT_TOL, rigid_cube=False, lift=0.0):
    """Recorre la secuencia interpolando y devuelve las colisiones encontradas.

    Devuelve (colisiones, holgura_minima_por_par). Cada colision es un dict
    {step, pair, gap}. Se reporta una vez por (paso, pareja), con la peor holgura.
    """
    q_prev = list(home)
    finger = 0.0
    holding = False
    found = {}
    min_gap = {}
    for index, step in enumerate(sequence):
        name = step.get('name', f'paso {index}')
        if step['type'] == 'gripper':
            closing = float(step['target']) > 0.0
            new_finger = CUBE_Q_HELD if closing else 0.0
            fingers = list(np.linspace(finger, new_finger, samples))
            qs = [q_prev] * samples
            holding_seq = [holding] * samples      # al abrir aun sujeta; al cerrar aun no
            holding_after = closing
        else:
            target = list(step['target'])
            qs = [list(np.array(q_prev) + (np.array(target) - np.array(q_prev)) * t)
                  for t in np.linspace(0.0, 1.0, samples + 1)[1:]]
            fingers = [finger] * samples
            holding_seq = [holding] * samples
            new_finger, holding_after, q_prev = finger, holding, target
        for q, fq, hold in zip(qs, fingers, holding_seq):
            arm = arm_boxes(q, fq, hold, rigid_cube, lift)
            for part in arm:
                for obs in obstacles:
                    if part.name == 'base' and obs.name in ('suelo', 'mesa'):
                        continue
                    gap = signed_gap(part, obs)
                    key = (part.name, obs.name)
                    min_gap[key] = min(min_gap.get(key, 9.0), gap)
                    if gap < -contact_tol:
                        found.setdefault((name, key), gap)
                        found[(name, key)] = min(found[(name, key)], gap)
            for a, b in itertools.combinations(arm, 2):
                if frozenset((a.name, b.name)) in SELF_SKIP:
                    continue
                gap = signed_gap(a, b)
                key = (a.name, b.name)
                min_gap[key] = min(min_gap.get(key, 9.0), gap)
                if gap < -contact_tol:
                    found[(name, key)] = min(found.get((name, key), 0.0), gap)
        finger, holding = new_finger, holding_after
    collisions = [{'step': s, 'pair': p, 'gap': g} for (s, p), g in found.items()]
    return collisions, min_gap


# --- Escenarios con el planificador real del sorter ---------------------------
GRID_X = (0.36, 0.43, 0.50)        # zona de entrada del generador: x <= 0.50
GRID_Y = (-0.28, 0.0, 0.28)
MIN_SEPARATION = 0.16           # separacion minima del generador (scene_logic.MIN_SEPARATION)


def plan_sequence(node, color, x, y, z=0.605):
    """Secuencia que el sorter generaria (sin enviar nada al controlador)."""
    node.start_step = lambda: None
    node.busy = False
    node.sequence = []
    node.failed_colors.clear()
    node.retry_counts[color] = 0
    node.plan_and_execute(color, x, y, z)
    return list(node.sequence) if node.busy else None


def run_scenarios(node, colors=('rojo', 'verde', 'azul'), grid_x=GRID_X,
                  grid_y=GRID_Y, neighbours=(False, True), samples=4,
                  progress=None, rigid_cube=False, cube_yaw_deg=45.0):
    """Revisa todas las combinaciones. Devuelve lista de resultados por escenario."""
    results = []
    for color, slot, nb, x, y in itertools.product(
            colors, (0, 1), neighbours, grid_x, grid_y):
        node.used_slots[color] = {1 - slot}            # fuerza el hueco `slot`
        placed = []
        if slot == 1:                                  # el hueco 0 ya tiene su cubo
            sx, sy = node.platform_slots[color][0]
            placed.append(placed_cube_box(
                'cubo_colocado', sx, sy, PLATFORM_TOP + CUBE / 2, math.atan2(sy, sx)))
        others = []
        if nb:                                         # vecinos a la distancia minima
            for dx, dy in ((0.0, MIN_SEPARATION), (0.0, -MIN_SEPARATION)):
                if abs(y + dy) <= 0.30:
                    others.append((x + dx, y + dy, TABLE_TOP + CUBE / 2))
        seq = plan_sequence(node, color, x, y)
        row = {'color': color, 'slot': slot, 'vecinos': nb, 'x': x, 'y': y}
        if seq is None:
            row.update(plan=False, colisiones=[], holgura={})
        else:
            cols, gaps = check_sequence(
                seq, world_boxes(others, extra=placed, cube_yaw_deg=cube_yaw_deg), samples=samples,
                rigid_cube=rigid_cube, lift=node.grasp_lift)
            row.update(plan=True, colisiones=cols, holgura=gaps)
        results.append(row)
        if progress:
            progress(len(results))
    return results


def run_scene(node, objects, samples=4, cube_yaw_deg=10.0):
    """Simula una escena completa en el orden de recogida del sorter.

    objects: lista de dicts con color, x, y (como las de scene_logic). Cada
    recogida se revisa contra los cubos que aun esperan y los ya colocados.
    Devuelve una fila por cubo: color, x, y, slot, plan, colisiones.
    """
    from robx7_control import placement
    remaining = [dict(o) for o in objects]
    for color in node.used_slots:
        node.used_slots[color] = set()
    placed_boxes, rows = [], []
    while remaining:
        target = placement.pick_order(remaining)[0]
        remaining.remove(target)
        color = target['color']
        slots = node.platform_slots[color]
        index = placement.first_free_slot(slots, node.used_slots[color])
        seq = plan_sequence(node, color, target['x'], target['y'])
        row = {'color': color, 'x': target['x'], 'y': target['y'], 'slot': index,
               'plan': seq is not None, 'colisiones': []}
        if seq is not None:
            waiting = [(o['x'], o['y'], TABLE_TOP + CUBE / 2) for o in remaining]
            cols, _ = check_sequence(
                seq, world_boxes(waiting, extra=placed_boxes, cube_yaw_deg=cube_yaw_deg),
                samples=samples, lift=node.grasp_lift)
            row['colisiones'] = cols
            sx, sy = slots[index]
            placed_boxes.append(placed_cube_box(
                'cubo_colocado', sx, sy, PLATFORM_TOP + CUBE / 2, math.atan2(sy, sx)))
            node.used_slots[color].add(index)
        rows.append(row)
    return rows


def summarize(results):
    """Texto resumen: planes imposibles, colisiones agrupadas y holguras criticas."""
    lines = []
    total = len(results)
    no_plan = [r for r in results if not r['plan']]
    bad = [r for r in results if r['colisiones']]
    lines.append(f'Escenarios: {total} | sin plan: {len(no_plan)} | '
                 f'con colision: {len(bad)}')
    groups = {}
    for r in bad:
        for c in r['colisiones']:
            key = (c['step'].split(' (')[0], c['pair'])
            g = groups.setdefault(key, {'n': 0, 'peor': 0.0})
            g['n'] += 1
            g['peor'] = min(g['peor'], c['gap'])
    if groups:
        lines.append('\nColisiones agrupadas (paso, pareja) -> escenarios afectados, '
                     'peor penetracion:')
        for (step, pair), g in sorted(groups.items(), key=lambda kv: kv[1]['peor']):
            lines.append(f'  {step:32s} {pair[0]} <-> {pair[1]:18s} '
                         f'{g["n"]:4d}  {-g["peor"] * 1000:6.1f} mm')
    worst = {}
    for r in results:
        for pair, gap in r['holgura'].items():
            worst[pair] = min(worst.get(pair, 9.0), gap)
    tight = sorted(((g, p) for p, g in worst.items() if g < 0.02), key=lambda t: t[0])
    if tight:
        lines.append('\nHolgura minima (<2 cm), negativa = penetracion:')
        for gap, pair in tight[:15]:
            lines.append(f'  {pair[0]:14s} <-> {pair[1]:18s} {gap * 1000:7.1f} mm')
    return '\n'.join(lines)


def main(args=None):
    import rclpy
    from robx7_control.sorter_node import SorterExecutor
    rclpy.init(args=args)
    node = SorterExecutor()
    node.target_colors = {'rojo', 'verde', 'azul'}
    node.state = 'DETECTAR'
    print('Revisando trayectorias del sorter contra la geometria del URDF/SDF...')
    results = run_scenarios(
        node, progress=lambda n: print(f'\r{n} escenarios', end='', flush=True))
    print()
    print(summarize(results))
    node.destroy_node()
    rclpy.shutdown()
    bad = sum(1 for r in results if r['colisiones'] or not r['plan'])
    raise SystemExit(1 if bad else 0)


if __name__ == '__main__':
    main()
