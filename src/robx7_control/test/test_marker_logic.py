import json

from robx7_control.marker_logic import (
    parse_detections,
    parse_state,
    state_rgb,
    state_text,
)


def _det(color, x=0.5, y=0.0, z=0.61, frame='base_link'):
    return {'color': color, 'frame_id': frame,
            'world_x': x, 'world_y': y, 'world_z': z}


def test_parse_detections_valid_and_ids():
    text = json.dumps([_det('rojo'), _det('verde'), _det('rojo', x=0.6)])
    result = parse_detections(text)
    assert [d['color'] for d in result] == ['rojo', 'verde', 'rojo']
    assert [d['marker_id'] for d in result] == [0, 10, 1]


def test_parse_detections_rejects_bad_input():
    assert parse_detections('no es json') == []
    assert parse_detections('{"a": 1}') == []
    assert parse_detections(None) == []
    text = json.dumps([
        _det('amarillo'),
        _det('rojo', frame='world'),
        {'color': 'azul', 'frame_id': 'base_link', 'world_x': 'x'},
        _det('azul', x=float('nan')),
        'basura',
    ])
    assert parse_detections(text) == []


def test_parse_detections_limits_per_class():
    text = json.dumps([_det('azul', x=i * 0.01) for i in range(15)])
    result = parse_detections(text)
    assert len(result) == 10
    assert len({d['marker_id'] for d in result}) == 10


def test_parse_state_and_text():
    info = parse_state(json.dumps({
        'state': 'TOMAR', 'color': 'rojo', 'ok': ['verde'], 'failed': [],
    }))
    assert info['state'] == 'TOMAR'
    text = state_text(info)
    assert 'TOMAR' in text and 'rojo' in text
    assert 'Listos: 1' in text and 'Fallidos: 0' in text


def test_parse_state_invalid_and_defaults():
    assert parse_state('x') is None
    assert parse_state('[]') is None
    assert parse_state('{"state": 3}') is None
    info = parse_state('{"state": "HOME"}')
    assert info['color'] is None and info['ok'] == []
    assert 'Objeto: -' in state_text(info)


def test_state_rgb():
    assert state_rgb('FIN')[1] == 1.0
    assert state_rgb('RECUPERACIÓN')[0] == 1.0 and state_rgb('RECUPERACIÓN')[1] < 0.5
    assert state_rgb('HOME') == (1.0, 1.0, 1.0)