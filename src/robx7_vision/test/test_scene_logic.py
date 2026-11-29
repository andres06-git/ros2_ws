import math
import os
import random
import xml.etree.ElementTree as ET

import pytest

from robx7_vision import scene_logic as sl

WORLD = os.path.join(
    os.path.dirname(__file__), '..', '..', 'robx7_bringup', 'worlds',
    'robx7_sorting_world.sdf')


def test_projection_matches_real_detector_log():
    # Valores tomados del log real del detector (centros en pixeles).
    for (x, y, z), (u, v) in {
        (0.6533, -0.2341, 0.61): (412, 278),
        (0.6177, 0.0, 0.61): (320, 292),
        (0.6304, 0.2264, 0.61): (231, 287),
    }.items():
        pu, pv = sl.project(x, y, z)
        assert abs(pu - u) < 1.5 and abs(pv - v) < 1.5


def test_cube_bbox_size_is_plausible():
    x0, y0, x1, y1 = sl.cube_bbox(0.48, 0.0)
    assert 24 < x1 - x0 < 32 and 24 < y1 - y0 < 32


def test_sample_scene_constraints_and_determinism():
    colors = ['rojo', 'rojo', 'verde', 'azul', 'azul', 'azul']
    a = sl.sample_scene_retry(random.Random(1), colors, yaw_max_deg=45)
    b = sl.sample_scene_retry(random.Random(1), colors, yaw_max_deg=45)
    assert a == b
    assert len({o['name'] for o in a}) == 6
    for i, o in enumerate(a):
        assert sl.ZONE['x'][0] <= o['x'] <= sl.ZONE['x'][1]
        assert sl.ZONE['y'][0] <= o['y'] <= sl.ZONE['y'][1]
        assert abs(o['yaw']) <= math.radians(45) + 1e-9
        for p in a[i + 1:]:
            assert not sl.too_close(o, p)


def test_sample_scene_respects_reachability_and_fails_cleanly():
    only_right = lambda x, y: y > 0.1  # noqa: E731
    for o in sl.sample_scene(random.Random(2), ['rojo', 'verde'], reachable=only_right):
        assert o['y'] > 0.1
    with pytest.raises(RuntimeError):
        sl.sample_scene(random.Random(3), ['rojo'], reachable=lambda x, y: False,
                        max_tries=50)


def test_reachability_with_real_ik():
    reach = sl.make_reach_check()
    if reach is None:
        pytest.skip('robx7_control no disponible')
    assert reach(0.48, 0.0) is True
    assert reach(0.10, 0.0) is False


def test_random_colors_and_names():
    rng = random.Random(0)
    for _ in range(50):
        colors = sl.random_colors(rng, per_color_max=2)
        assert 3 <= len(colors) <= 6
        assert all(colors.count(c) <= 2 for c in sl.COLORS)
    assert sl.assign_names(['rojo', 'rojo', 'azul']) == [
        'red_object', 'red_object_2', 'blue_object']


def test_sample_light_ranges():
    rng = random.Random(0)
    for _ in range(50):
        light = sl.sample_light(rng)
        assert all(0.0 <= c <= 1.0 for c in light['diffuse'])
        assert light['direction'][2] == -1.0


@pytest.mark.skipif(not os.path.exists(WORLD), reason='mundo no disponible')
def test_generate_world_adds_unique_cubes():
    text = open(WORLD, encoding='utf-8').read()
    out = sl.generate_world(text, per_color=2)
    root = ET.fromstring(out)
    names = [m.get('name') for m in root.find('world').findall('model')]
    assert len(names) == len(set(names))
    for name in sl.all_cube_names(2):
        assert name in names
    assert 'red_object_2' not in text
    assert sl.generate_world(text, per_color=1) == text


class FakeRunner:
    def __init__(self, ok=True):
        self.calls, self.ok = [], ok

    def __call__(self, cmd):
        self.calls.append(cmd)
        return (0, 'data: true') if self.ok else (1, 'timeout')


def test_controller_commands_and_parking():
    runner = FakeRunner()
    ctl = sl.SceneController(runner=runner, cli='ign')
    objects = [{'name': 'red_object', 'x': 0.4, 'y': -0.1, 'yaw': 0.5, 'color': 'rojo'}]
    assert ctl.apply_scene(objects, sl.all_cube_names(2)) == []
    assert len(runner.calls) == 6
    first = runner.calls[0]
    assert first[:5] == ['ign', 'service', '-s', '/world/robx7_sorting_world/set_pose', '--reqtype']
    assert 'name: "red_object"' in first[-1] and 'x: 0.40000' in first[-1]
    parked = [c[-1] for c in runner.calls[1:]]
    assert all('z: 0.03000' in r for r in parked)


def test_set_light_request_includes_intensity():
    runner = FakeRunner()
    ctl = sl.SceneController(runner=runner, cli='ign')
    ok, _ = ctl.set_light({'diffuse': (0.5, 0.5, 0.5), 'direction': (0.1, 0.0, -1.0)})
    request = runner.calls[0][-1]
    assert ok and 'intensity: 1' in request and 'type: DIRECTIONAL' in request
    assert '/light_config' in runner.calls[0][3]


def test_controller_reports_failures():
    ctl = sl.SceneController(runner=FakeRunner(ok=False), cli="ign", retry_wait=0)
    fails = ctl.apply_scene(
        [{'name': 'red_object', 'x': 0.4, 'y': 0, 'yaw': 0, 'color': 'rojo'}], ['red_object'])
    assert fails and fails[0][0] == 'red_object'
    ok, _ = ctl.set_light({'diffuse': (0.5, 0.5, 0.5), 'direction': (0, 0, -1)})
    assert not ok


def test_controller_retries_then_succeeds():
    class Flaky:
        def __init__(self):
            self.calls = 0

        def __call__(self, cmd):
            self.calls += 1
            return (1, 'Service call timed out') if self.calls < 3 else (0, 'data: true')

    runner = Flaky()
    ctl = sl.SceneController(runner=runner, cli='ign', retry_wait=0)
    ok, _ = ctl.set_pose('red_object', 0.4, 0.0, sl.CUBE_Z)
    assert ok and runner.calls == 3


def test_controller_gives_up_after_retries():
    runner = FakeRunner(ok=False)
    ctl = sl.SceneController(runner=runner, cli='ign', retries=3, retry_wait=0)
    ok, _ = ctl.set_pose('red_object', 0.4, 0.0, sl.CUBE_Z)
    assert not ok and len(runner.calls) == 3


def test_too_close_uses_gripper_frame():
    # A y = 0 el eje lateral coincide con el eje y del mundo.
    assert sl.too_close({'x': 0.4, 'y': 0.0}, {'x': 0.4, 'y': 0.15})
    assert not sl.too_close({'x': 0.4, 'y': 0.0}, {'x': 0.4, 'y': 0.19})
    # En el borde, 0.16 m en y del mundo son menos de 0.16 m laterales: estorba.
    assert sl.too_close({'x': 0.40, 'y': 0.28}, {'x': 0.40, 'y': 0.12})
    # Uno delante de otro (radial) a 0.12 m no choca.
    assert not sl.too_close({'x': 0.36, 'y': 0.0}, {'x': 0.48, 'y': 0.0})
    # Demasiado cerca en cualquier direccion.
    assert sl.too_close({'x': 0.4, 'y': 0.0}, {'x': 0.45, 'y': 0.05})
