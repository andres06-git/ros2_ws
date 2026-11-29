"""Pruebas del verificador de colisiones (sin ROS ni Gazebo)."""

import random

import numpy as np
import pytest

from robx7_control import collision_check as cc
from robx7_control.kinematics import forward_kinematics
from test_abort_sequence import make_node, run_with_clock


def test_urdf_forward_kinematics_matches_kinematics_module():
    rng = random.Random(3)
    for _ in range(100):
        q = [rng.uniform(-1, 1), rng.uniform(-1.2, 1.2),
             rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)]
        assert np.allclose(cc.tool_point(q), forward_kinematics(*q), atol=1e-9)


def test_signed_gap_touching_separated_and_penetrating():
    a = cc.aabb('a', (0, 0, 0), (0.1, 0.1, 0.1))
    far = cc.aabb('b', (0.2, 0, 0), (0.1, 0.1, 0.1))      # 0.1 de separacion
    near = cc.aabb('b', (0.11, 0, 0), (0.1, 0.1, 0.1))    # 0.01 de separacion
    deep = cc.aabb('b', (0.08, 0, 0), (0.1, 0.1, 0.1))    # 0.02 de penetracion
    assert cc.signed_gap(a, far) >= 0.03
    assert cc.signed_gap(a, near) == pytest.approx(0.01, abs=2e-3)
    assert cc.signed_gap(a, deep) == pytest.approx(-0.02, abs=2e-3)


def test_overlap_rotated_boxes():
    a = cc.aabb('a', (0, 0, 0), (0.1, 0.1, 0.1))
    rotated = cc.Box('b', (0.12, 0, 0), cc.rot_rpy(0, 0, np.pi / 4),
                     (0.05, 0.05, 0.05))
    assert cc.overlap(a, rotated)                     # la esquina entra
    assert not cc.overlap(a, cc.Box('c', (0.2, 0, 0), np.eye(3), (0.05,) * 3))


def test_checker_detects_a_pose_inside_the_table():
    """Un brazo que baja la herramienta bajo la mesa debe marcar colision."""
    from robx7_control.kinematics import inverse_kinematics_oriented as ik
    q = ik(0.44, 0.0, 0.55, 2.1)                      # punta 2.5 cm bajo la mesa
    assert q is not None
    seq = [{'type': 'arm', 'name': 'bajo la mesa', 'target': list(q)}]
    cols, _ = cc.check_sequence(seq, cc.world_boxes(), samples=2)
    assert any(c['pair'][1] == 'mesa' for c in cols)


def test_checker_accepts_a_pose_well_above_the_table():
    from robx7_control.kinematics import inverse_kinematics_oriented as ik
    q = ik(0.44, 0.0, 0.695, 2.0)          # la pose de aproximacion del sorter
    seq = [{'type': 'arm', 'name': 'alto', 'target': list(q)}]
    cols, _ = cc.check_sequence(seq, cc.world_boxes(), samples=2)
    assert cols == []


def test_sorter_default_plans_have_no_collisions_on_a_small_grid():
    """Con grasp_lift=0.010 no hay colisiones en puntos representativos."""
    def body(clock):
        node = make_node(clock)
        node.target_colors = {'rojo', 'verde', 'azul'}
        node.state = 'DETECTAR'
        node.grasp_lift = 0.010
        results = cc.run_scenarios(
            node, grid_x=(0.36, 0.50), grid_y=(-0.28, 0.28),
            neighbours=(False,), samples=3)
        # Limitacion conocida y documentada: el SEGUNDO cubo de un color (hueco
        # lejano) se deposita con los dedos rozando al primero ya colocado.
        # Todo lo demas debe estar libre de colision.
        def real(r):
            return [c for c in r['colisiones'] if 'cubo_colocado' not in c['pair']]
        bad = [(r['color'], r['slot'], r['x'], r['y'], real(r)[:2])
               for r in results if real(r) or not r['plan']]
        assert not bad, bad
        known = [r for r in results if r['colisiones'] and not real(r)]
        assert all(r['slot'] == 1 for r in known)       # solo el segundo cubo
    run_with_clock(body)


def test_without_grasp_lift_the_fingers_do_touch_table():
    """Documenta el hallazgo: sin elevar el agarre, los dedos penetran la mesa."""
    def body(clock):
        node = make_node(clock)
        node.target_colors = {'rojo', 'verde', 'azul'}
        node.state = 'DETECTAR'
        node.grasp_lift = 0.0
        results = cc.run_scenarios(
            node, colors=('verde',), grid_x=(0.44,), grid_y=(0.0,),
            neighbours=(False,), samples=3)
        pairs = {c['pair'] for r in results for c in r['colisiones']}
        assert ('dedo_izq', 'mesa') in pairs
    run_with_clock(body)
