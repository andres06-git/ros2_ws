"""Cinematica de posicion para el manipulador robx7 de cuatro GDL.

Este modulo es independiente de ROS 2. Modela la geometria que aparece en el
URDF/Xacro del usuario:

    q1 = base_first_joint       giro de la base, eje Z
    q2 = first_second_joint     hombro
    q3 = second_third_joint     codo
    q4 = third_fourth_joint     articulacion de muneca

Los tres ultimos angulos producen movimiento en el mismo plano vertical. El
punto calculado por forward_kinematics es el punto medio entre las puntas de
los dedos, aproximado sobre el eje longitudinal de la herramienta.

IMPORTANTE: la IK resuelve POSICION (x, y, z), no una orientacion cartesiana
completa. Se usa Damped Least Squares para resolver los tres angulos planares
con sus limites articulares. No necesita MoveIt ni SciPy.
"""

from __future__ import annotations

import itertools
import math
from typing import Optional, Sequence, Tuple

# Geometria obtenida del Xacro del robx7 del usuario (metros).
SHOULDER_HEIGHT = 0.10 + 0.10  # base_link_height + first_link_length
L2 = 0.40                      # second_link_length
L3 = 0.30                      # third_link_length
L4 = 0.18                      # fourth_link_length

# Distancia desde gripper_base hasta la punta de cada dedo:
# gripper_base_length/2 + gripper_finger_length = 0.025 + 0.15.
GRIPPER_TIP_OFFSET = 0.025 + 0.15
L_TOOL = L4 + GRIPPER_TIP_OFFSET  # tramo final, alineado con el cuarto eslabon

Q1_LIMITS = (-math.pi, math.pi)
Q2_LIMITS = (-math.pi / 2.0, math.pi / 2.0)
Q3_LIMITS = (-math.pi / 2.0, math.pi / 2.0)
Q4_LIMITS = (-math.pi / 2.0, math.pi / 2.0)

ARM_JOINT_NAMES = (
    "base_first_joint",
    "first_second_joint",
    "second_third_joint",
    "third_fourth_joint",
)

# Semillas deterministas para evitar depender de valores aleatorios.
_SEED_VALUES = (-1.2, -0.6, 0.0, 0.6, 1.2)
_MAX_STEP = 0.20
_DAMPING = 0.035
_MAX_ITERATIONS = 240
_DEFAULT_TOLERANCE = 1.0e-4


def _within(value: float, limits: Tuple[float, float], eps: float = 1.0e-8) -> bool:
    return limits[0] - eps <= value <= limits[1] + eps


def _clamp(value: float, limits: Tuple[float, float]) -> float:
    return min(limits[1], max(limits[0], value))


def _planar_position(q2: float, q3: float, q4: float) -> Tuple[float, float]:
    """Posicion (radio, z) del punto medio de las puntas de los dedos."""
    a2 = q2
    a3 = q2 + q3
    a4 = q2 + q3 + q4

    radius = (
        L2 * math.sin(a2)
        + L3 * math.sin(a3)
        + L_TOOL * math.sin(a4)
    )
    z = (
        SHOULDER_HEIGHT
        + L2 * math.cos(a2)
        + L3 * math.cos(a3)
        + L_TOOL * math.cos(a4)
    )
    return radius, z


def forward_kinematics(
    q1: float, q2: float, q3: float, q4: float
) -> Tuple[float, float, float]:
    """Calcula (x, y, z) del punto medio entre las puntas de los dedos, en world."""
    radius, z = _planar_position(q2, q3, q4)
    return radius * math.cos(q1), radius * math.sin(q1), z


def _solve_from_seed(
    target_r: float,
    target_z: float,
    seed: Sequence[float],
    tolerance: float,
) -> Optional[Tuple[float, float, float]]:
    """Resuelve el problema planar 3R mediante Damped Least Squares."""
    q2 = _clamp(float(seed[0]), Q2_LIMITS)
    q3 = _clamp(float(seed[1]), Q3_LIMITS)
    q4 = _clamp(float(seed[2]), Q4_LIMITS)
    damping2 = _DAMPING * _DAMPING

    for _ in range(_MAX_ITERATIONS):
        a2 = q2
        a3 = q2 + q3
        a4 = q2 + q3 + q4

        s2, s3, s4 = math.sin(a2), math.sin(a3), math.sin(a4)
        c2, c3, c4 = math.cos(a2), math.cos(a3), math.cos(a4)

        radius = L2 * s2 + L3 * s3 + L_TOOL * s4
        z = SHOULDER_HEIGHT + L2 * c2 + L3 * c3 + L_TOOL * c4
        error_r = target_r - radius
        error_z = target_z - z
        error_norm = math.hypot(error_r, error_z)

        if error_norm <= tolerance:
            return q2, q3, q4

        # Jacobiano de la posicion planar con respecto a (q2, q3, q4).
        jr = (
            L2 * c2 + L3 * c3 + L_TOOL * c4,
            L3 * c3 + L_TOOL * c4,
            L_TOOL * c4,
        )
        jz = (
            -L2 * s2 - L3 * s3 - L_TOOL * s4,
            -L3 * s3 - L_TOOL * s4,
            -L_TOOL * s4,
        )

        # delta_q = J.T * inv(J * J.T + lambda^2 I) * error.
        b11 = sum(v * v for v in jr) + damping2
        b12 = sum(a * b for a, b in zip(jr, jz))
        b22 = sum(v * v for v in jz) + damping2
        determinant = b11 * b22 - b12 * b12
        if abs(determinant) < 1.0e-15:
            return None

        v1 = (b22 * error_r - b12 * error_z) / determinant
        v2 = (-b12 * error_r + b11 * error_z) / determinant
        delta = [jr[i] * v1 + jz[i] * v2 for i in range(3)]

        largest = max(abs(value) for value in delta)
        if largest > _MAX_STEP:
            scale = _MAX_STEP / largest
            delta = [value * scale for value in delta]

        q2 = _clamp(q2 + delta[0], Q2_LIMITS)
        q3 = _clamp(q3 + delta[1], Q3_LIMITS)
        q4 = _clamp(q4 + delta[2], Q4_LIMITS)

    return None


def inverse_kinematics(
    x: float,
    y: float,
    z: float,
    seed: Optional[Sequence[float]] = None,
    tolerance: float = _DEFAULT_TOLERANCE,
) -> Optional[Tuple[float, float, float, float]]:
    """Devuelve (q1, q2, q3, q4) para alcanzar un punto cartesiano.

    Args:
        x, y, z: coordenadas del punto medio de las puntas de los dedos, en
            metros y expresadas en el marco ``world``.
        seed: postura inicial preferida. Puede contener (q1,q2,q3,q4) o solo
            (q2,q3,q4). Se usa para favorecer soluciones cercanas a la postura
            actual y reducir saltos entre movimientos.
        tolerance: error cartesiano maximo aceptado, en metros.

    Returns:
        Tupla de cuatro angulos en radianes, o None si no encuentra una
        solucion dentro de los limites articulares.

    Nota:
        La solucion no impone una orientacion fija de la pinza. Para el agarre,
        las poses de aproximacion y toma deben comprobarse en Gazebo y ajustarse
        usando el TCP real y la geometria de los dedos.
    """
    values = (x, y, z, tolerance)
    if not all(math.isfinite(float(v)) for v in values) or tolerance <= 0.0:
        return None

    radius = math.hypot(x, y)
    if radius > 1.0e-9:
        q1 = math.atan2(y, x)
    elif seed is not None and len(seed) == 4:
        q1 = float(seed[0])
    else:
        q1 = 0.0
    q1 = _clamp(q1, Q1_LIMITS)

    if seed is None:
        preferred = (0.0, 0.0, 0.0)
        seeds = list(itertools.product(_SEED_VALUES, repeat=3))
    else:
        if len(seed) == 4:
            preferred = (float(seed[1]), float(seed[2]), float(seed[3]))
        elif len(seed) == 3:
            preferred = (float(seed[0]), float(seed[1]), float(seed[2]))
        else:
            raise ValueError("seed debe contener 3 o 4 angulos")
        seeds = [preferred] + list(itertools.product(_SEED_VALUES, repeat=3))

    best_solution = None
    best_cost = float("inf")
    for initial in seeds:
        solution = _solve_from_seed(radius, z, initial, tolerance)
        if solution is None:
            continue

        # Escoge la solucion mas cercana a la semilla (o a cero si no se dio una).
        cost = sum((solution[i] - preferred[i]) ** 2 for i in range(3))
        if cost < best_cost:
            best_solution = solution
            best_cost = cost

    if best_solution is None:
        return None

    result = (q1, best_solution[0], best_solution[1], best_solution[2])
    if not all(_within(q, limits) for q, limits in zip(
        result, (Q1_LIMITS, Q2_LIMITS, Q3_LIMITS, Q4_LIMITS)
    )):
        return None

    # Comprobacion final independiente del proceso iterativo.
    fx, fy, fz = forward_kinematics(*result)
    if math.sqrt((fx - x) ** 2 + (fy - y) ** 2 + (fz - z) ** 2) > tolerance * 1.5:
        return None
    return result

def inverse_kinematics_oriented(
    x: float,
    y: float,
    z: float,
    tool_pitch: float,
    seed: Optional[Sequence[float]] = None,
    tolerance: float = _DEFAULT_TOLERANCE,
) -> Optional[Tuple[float, float, float, float]]:
    """IK analitica para posicion y orientacion del gripper.

    tool_pitch es la suma q2 + q3 + q4.
    0 rad = herramienta hacia arriba.
    pi rad = herramienta hacia abajo.
    """

    values = (x, y, z, tool_pitch, tolerance)
    if not all(math.isfinite(float(v)) for v in values) or tolerance <= 0:
        return None

    radius = math.hypot(x, y)

    if radius > 1.0e-9:
        q1 = math.atan2(y, x)
    elif seed is not None and len(seed) == 4:
        q1 = float(seed[0])
    else:
        q1 = 0.0

    q1 = _clamp(q1, Q1_LIMITS)

    # Posicion de la muneca, descontando la herramienta.
    wrist_r = radius - L_TOOL * math.sin(tool_pitch)
    wrist_z = z - SHOULDER_HEIGHT - L_TOOL * math.cos(tool_pitch)

    distance2 = wrist_r**2 + wrist_z**2

    # Ley de cosenos para los dos primeros eslabones.
    cos_q3 = (
        distance2 - L2**2 - L3**2
    ) / (2.0 * L2 * L3)

    if cos_q3 < -1.0 - 1.0e-9 or cos_q3 > 1.0 + 1.0e-9:
        return None

    cos_q3 = _clamp(cos_q3, (-1.0, 1.0))
    angle_q3 = math.acos(cos_q3)

    candidates = []

    preferred = (0.0, 0.0, 0.0, 0.0)
    if seed is not None:
        if len(seed) == 4:
            preferred = tuple(float(v) for v in seed)
        else:
            raise ValueError("seed debe contener 4 angulos")

    # Dos configuraciones geometricas posibles del codo.
    for q3 in (angle_q3, -angle_q3):
        q2 = (
            math.atan2(wrist_r, wrist_z)
            - math.atan2(
                L3 * math.sin(q3),
                L2 + L3 * math.cos(q3),
            )
        )

        q4 = tool_pitch - q2 - q3

        result = (q1, q2, q3, q4)

        limits = (Q1_LIMITS, Q2_LIMITS, Q3_LIMITS, Q4_LIMITS)

        if not all(
            _within(value, limit)
            for value, limit in zip(result, limits)
        ):
            continue

        actual = forward_kinematics(*result)

        if math.dist(actual, (x, y, z)) > tolerance * 1.5:
            continue

        candidates.append(result)

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda solution: sum(
            (solution[i] - preferred[i]) ** 2
            for i in range(4)
        ),
    )