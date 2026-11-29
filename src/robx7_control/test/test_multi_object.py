"""Pruebas de varios cubos por color (huecos de plataforma, escena vacia).

No necesitan Gazebo: se usa el nodo real con modulos ROS de reemplazo y se
simula la ejecucion de la secuencia saltando directo a VERIFICAR."""

import json
import types

import pytest

from robx7_control import placement
from test_abort_sequence import (  # noqa: F401
    Clock, make_node, run_with_clock, sorter_node,
)


# ---------------------------------------------------------------- placement
def test_slots_are_filled_far_first_on_every_platform():
    # Medido en Gazebo (semilla 21): con el orden cercano-primero el segundo cubo
    # empujaba al primero fuera de la plataforma; lejano-primero, no.
    for dest_y in (-0.22, 0.0, 0.22):
        slots = placement.slot_positions(dest_y, 'x', 2)
        assert slots == [pytest.approx((0.655, dest_y)), pytest.approx((0.585, dest_y))]


def test_near_first_is_still_available_for_far_slots_out_of_reach():
    slots = placement.slot_positions(0.22, 'x', 2, far_first=False)
    assert slots == [pytest.approx((0.585, 0.22)), pytest.approx((0.655, 0.22))]


def test_slots_are_spaced_more_than_a_cube():
    for axis in ('x', 'y'):
        (ax, ay), (bx, by) = placement.slot_positions(0.22, axis, 2)
        assert ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 >= 0.065


def test_slot_tolerance_separates_neighbours():
    assert placement.SLOT_TOLERANCE < 0.07


def test_slot_index_and_occupancy():
    slots = placement.slot_positions(0.0, 'x', 2)
    assert placement.slot_index_at(slots, 0.65, 0.01) == 0      # lejano
    assert placement.slot_index_at(slots, 0.59, -0.01) == 1     # cercano
    assert placement.slot_index_at(slots, 0.45, 0.0) is None
    assert placement.occupied_slots(slots, [(0.655, 0.0)]) == {0}
    assert placement.first_free_slot(slots, {0}) == 1
    assert placement.first_free_slot(slots, {0, 1}) is None


def test_on_platform_excludes_input_zone():
    slots = placement.slot_positions(0.22, 'x', 2)
    assert placement.on_platform(slots, 0.62, 0.22)
    assert not placement.on_platform(slots, 0.52, 0.22)   # borde de la zona de entrada
    assert not placement.on_platform(slots, 0.62, 0.0)    # otra plataforma


def test_dedupe_only_same_color_and_close():
    items = [{'color': 'rojo', 'x': 0.4, 'y': 0.0},
             {'color': 'rojo', 'x': 0.41, 'y': 0.0},
             {'color': 'azul', 'x': 0.4, 'y': 0.0},
             {'color': 'rojo', 'x': 0.4, 'y': 0.2}]
    assert len(placement.dedupe(items)) == 3


def test_pick_order_nearest_to_base_first():
    items = [{'color': 'rojo', 'x': 0.5, 'y': 0.2},
             {'color': 'azul', 'x': 0.35, 'y': 0.0}]
    assert placement.pick_order(items)[0]['color'] == 'azul'


# -------------------------------------------------------------------- nodo
def det(color, x, y, z=0.605):
    return {'color': color, 'frame_id': 'base_link',
            'world_x': x, 'world_y': y, 'world_z': z}


def feed(node, *detections):
    node.detection_callback(types.SimpleNamespace(data=json.dumps(list(detections))))


def new_node(clock):
    node = make_node(clock)
    node.target_colors = {'rojo', 'verde', 'azul'}
    node.state = 'DETECTAR'
    node.active_color = None
    return node


def finish_cycle_at_slot(node, clock):
    """Termina la secuencia de pick&place y confirma el cubo en su hueco."""
    assert node.busy and node.sequence_kind == 'pick_place'
    color = node.active_color
    _, sx, sy = node.active_slot
    node.state = 'HOME'
    node.finish_sequence()
    assert node.state == 'VERIFICAR'
    feed(node, det(color, sx, sy, 0.62))
    return color


def test_two_red_cubes_fill_both_slots_in_order():
    def body(clock):
        node = new_node(clock)
        feed(node, det('rojo', 0.45, 0.10), det('rojo', 0.45, -0.10))
        assert node.busy and node.active_color == 'rojo'
        assert node.active_slot[0] == 0
        first = node.active_slot[1:]
        finish_cycle_at_slot(node, clock)
        assert node.placed_count['rojo'] == 1 and node.state == 'DETECTAR'

        # Segundo ciclo: el primer cubo ya se ve en la plataforma.
        node.busy = False
        feed(node, det('rojo', 0.45, -0.10), det('rojo', *first, 0.62))
        assert node.busy and node.active_slot[0] == 1
        assert node.active_slot[1:] != first
        finish_cycle_at_slot(node, clock)
        assert node.placed_count['rojo'] == 2
    run_with_clock(body)


def test_verification_ignores_cube_in_other_slot():
    def body(clock):
        node = new_node(clock)
        feed(node, det('verde', 0.45, 0.0))
        _, sx, sy = node.active_slot
        node.state = 'HOME'
        node.finish_sequence()
        # Solo hay un cubo verde, pero en el hueco equivocado (el vecino).
        feed(node, det('verde', sx - 0.07, sy, 0.62))
        assert node.placed_count['verde'] == 0 and node.state == 'VERIFICAR'
        feed(node, det('verde', sx, sy, 0.62))
        assert node.placed_count['verde'] == 1
    run_with_clock(body)


def test_scene_is_cleared_only_after_confirm_time():
    def body(clock):
        node = new_node(clock)
        feed(node, det('azul', 0.45, 0.0))
        finish_cycle_at_slot(node, clock)
        node.busy = False
        feed(node)                       # nada pendiente: empieza la cuenta
        assert not node.scene_cleared and node.state == 'DETECTAR'
        clock.now += node.clear_confirm_time - 0.5
        feed(node)
        assert not node.scene_cleared
        clock.now += 1.0
        feed(node)
        assert node.scene_cleared and node.state == 'FIN'
    run_with_clock(body)


def test_transient_loss_does_not_end_run_if_cube_reappears():
    def body(clock):
        node = new_node(clock)
        feed(node, det('rojo', 0.45, 0.1))
        finish_cycle_at_slot(node, clock)
        node.busy = False
        feed(node)
        clock.now += 2.0
        feed(node, det('rojo', 0.45, -0.1))       # reaparece otro cubo
        assert node.busy and not node.scene_cleared
    run_with_clock(body)


def test_cube_already_on_platform_is_not_picked():
    def body(clock):
        node = new_node(clock)
        feed(node, det('verde', 0.62, 0.0, 0.62))
        assert not node.busy
        assert node.already_in_place['verde'] == {node.platform_slots['verde'].index(
            min(node.platform_slots['verde'], key=lambda s: abs(s[0] - 0.62)))} \
            or node.already_in_place['verde']
        clock.now += node.clear_confirm_time + 0.1
        feed(node, det('verde', 0.62, 0.0, 0.62))
        feed(node, det('verde', 0.62, 0.0, 0.62))
        assert node.scene_cleared
        assert node.placed_count['verde'] == 0
    run_with_clock(body)


def test_new_cube_avoids_slot_occupied_by_preexisting_cube():
    def body(clock):
        node = new_node(clock)
        pre = node.platform_slots['azul'][0]
        feed(node, det('azul', *pre, 0.62), det('azul', 0.45, 0.0))
        assert node.busy and node.active_slot[0] == 1
    run_with_clock(body)


def test_full_platform_marks_color_failed():
    def body(clock):
        node = new_node(clock)
        a, b = node.platform_slots['rojo']
        feed(node, det('rojo', *a, 0.62), det('rojo', *b, 0.62), det('rojo', 0.45, 0.0))
        assert not node.busy
        assert 'rojo' in node.failed_colors
    run_with_clock(body)


def test_duplicate_detection_of_same_cube_is_one_cube():
    def body(clock):
        node = new_node(clock)
        items = node._candidates([det('rojo', 0.45, 0.1), det('rojo', 0.452, 0.101)])
        assert len(items) == 1
    run_with_clock(body)


@pytest.mark.parametrize('color,dest_y', [('rojo', -0.22), ('verde', 0.0), ('azul', 0.22)])
@pytest.mark.parametrize('slot', [0, 1])
def test_every_slot_is_plannable_from_the_input_zone(color, dest_y, slot):
    """La IK y las trayectorias existen para todos los huecos de las 3 plataformas."""
    def body(clock):
        node = new_node(clock)
        node.used_slots[color] = {1 - slot}      # fuerza el hueco `slot`
        for x, y in ((0.36, -0.28), (0.45, 0.0), (0.50, 0.28)):
            node.busy = False
            node.state = 'DETECTAR'
            node.failed_colors.clear()
            node.retry_counts[color] = 0
            node.plan_and_execute(color, x, y, 0.605)
            assert node.busy, f'{color} slot {slot} desde ({x},{y}): sin plan'
            assert node.active_slot[0] == slot
    run_with_clock(body)


def test_last_deposit_step_has_wider_tolerance_only_there():
    def body(clock):
        node = new_node(clock)
        node.plan_and_execute('azul', 0.49, -0.025, 0.605)
        wide = [s for s in node.sequence if 'tolerance' in s]
        assert len(wide) == 1 and wide[0]['name'] == 'Depositar cubo (8/8)'
        assert wide[0]['tolerance'] == node.place_tolerance > node.joint_tolerance
    run_with_clock(body)


def test_cube_metrics_are_recorded_with_position_error():
    def body(clock):
        node = new_node(clock)
        feed(node, det('rojo', 0.45, 0.10))
        clock.now += 40.0
        color = node.active_color
        _, sx, sy = node.active_slot
        node.state = 'HOME'
        node.finish_sequence()
        feed(node, det(color, sx + 0.003, sy - 0.004, 0.62))   # 5 mm del centro
        assert len(node.cube_metrics) == 1
        m = node.cube_metrics[0]
        assert m['color'] == 'rojo' and m['hueco'] == 1
        assert m['error_mm'] == pytest.approx(5.0, abs=0.2)
        assert m['tiempo_s'] >= 40.0
    run_with_clock(body)


def test_grasp_diagnostic_logs_without_breaking_the_cycle():
    def body(clock):
        node = new_node(clock)
        node.plan_and_execute('rojo', 0.48, -0.219, 0.610)
        assert node.busy and node.grasp_target == (0.48, -0.219, 0.610)
        messages = []
        node.get_logger = lambda: types.SimpleNamespace(
            info=messages.append, warning=messages.append, error=messages.append)
        from robx7_control.kinematics import inverse_kinematics_oriented as ik
        q = ik(0.48, -0.219, 0.610, 2.1, seed=ik(0.48, -0.219, 0.70, 2.0))
        node.current_positions = dict(zip(node.arm_joint_names, q))
        node.log_grasp_diagnostic()
        assert any('[AGARRE]' in m and 'x=+0.0' in m for m in messages)
    run_with_clock(body)


def test_recovery_entries_are_counted():
    def body(clock):
        node = new_node(clock)
        assert node.recovery_count == 0
        node.state = 'TOMAR'
        node.set_state('RECUPERACIÓN', 'prueba')
        assert node.recovery_count == 1
        node.set_state('RECUPERACIÓN', 'repetido')      # mismo estado: no cuenta otra vez
        assert node.recovery_count == 1
    run_with_clock(body)


def test_sorter_waits_for_scene_ready_before_picking():
    def body(clock):
        node = new_node(clock)
        node.wait_for_scene = True
        node.scene_ready = False
        feed(node, det('rojo', 0.45, 0.10))
        assert not node.busy                       # escena aun sin confirmar
        clock.now += 60.0
        node.control_loop()                        # y el timeout de deteccion no corre
        assert node.state == 'DETECTAR' and not node.failed_colors
        node.scene_ready_callback(types.SimpleNamespace(data='{}'))
        feed(node, det('rojo', 0.45, 0.10))
        assert node.busy and node.active_color == 'rojo'
    run_with_clock(body)


def test_cycles_are_counted_including_retries():
    def body(clock):
        node = new_node(clock)
        feed(node, det('rojo', 0.45, 0.10))
        assert node.cycles_started == 1
        # El ciclo falla (el cubo no aparece en su hueco) y se reintenta.
        node.busy = False
        node.state = 'DETECTAR'
        feed(node, det('rojo', 0.45, 0.10))
        assert node.cycles_started == 2
        finish_cycle_at_slot(node, clock)
        assert node.placed_count['rojo'] == 1
        assert node.cycles_started == 2        # 1 cubo verificado en 2 ciclos
    run_with_clock(body)


def test_sorter_continues_if_scene_ready_never_arrives():
    from test_abort_sequence import make_node, run_with_clock

    def body(clock):
        node = make_node(clock)
        node.state = 'DETECTAR'
        node.wait_for_scene = True
        node.scene_ready = False
        node.scene_ready_timeout = 90.0
        node.run_start_time = clock()
        clock.now += 60.0
        node.control_loop()
        assert node.scene_ready is False            # aun dentro del plazo
        clock.now += 31.0
        node.control_loop()
        assert node.scene_ready is True             # vencio: sigue sin /scene/ready
    run_with_clock(body)


def test_scene_ready_timeout_zero_waits_forever():
    from test_abort_sequence import make_node, run_with_clock

    def body(clock):
        node = make_node(clock)
        node.state = 'DETECTAR'
        node.scene_ready = False
        node.scene_ready_timeout = 0.0
        node.run_start_time = clock()
        clock.now += 10000.0
        node.control_loop()
        assert node.scene_ready is False
    run_with_clock(body)
