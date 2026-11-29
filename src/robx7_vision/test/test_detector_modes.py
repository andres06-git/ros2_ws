"""Prueba del detector en modo HSV y en modo IA con ROS simulado.

Solo corre si ROS 2 no esta instalado (usa modulos de reemplazo); con ROS real
se omite, porque necesitaria nodos y TF reales.
"""
import json
import os
import random
import sys
import types

import cv2
import numpy as np
import pytest

try:
    import rclpy  # noqa: F401
    REAL_ROS = True
except ImportError:
    REAL_ROS = False

TABLE = (59, 97, 140)
PLATE = {'rojo': (107, 107, 217), 'verde': (107, 217, 107), 'azul': (217, 107, 107)}
CUBE = {'rojo': (0, 0, 255), 'verde': (0, 255, 0), 'azul': (255, 0, 0)}
POSITIONS = {'rojo': (412, 278), 'verde': (320, 292), 'azul': (231, 287)}


def install_stubs(params):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class Log:
        def info(self, *a, **k):
            pass
        warning = error = info

    class Pub:
        def __init__(self):
            self.msgs = []

        def publish(self, msg):
            self.msgs.append(msg)

    class Param:
        def __init__(self, value):
            self.value = value

    class Node:
        def __init__(self, name):
            self.pubs = []

        def declare_parameter(self, name, default):
            return Param(params.get(name, default))

        def get_logger(self):
            return Log()

        def create_subscription(self, *a, **k):
            return None

        def create_publisher(self, msg_type, topic, qos):
            pub = Pub()
            self.pubs.append((topic, pub))
            return pub

        def destroy_node(self):
            pass

    class PointStamped:
        def __init__(self):
            self.header = types.SimpleNamespace(stamp=0, frame_id='')
            self.point = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)

    class Bridge:
        def imgmsg_to_cv2(self, msg, desired_encoding=None):
            return msg.frame.copy()

        def cv2_to_imgmsg(self, frame, encoding=None):
            return types.SimpleNamespace(header=None, frame=frame)

    class StringMsg:
        def __init__(self):
            self.data = ''

    mod('rclpy')
    mod('rclpy.node', Node=Node)
    mod('rclpy.time', Time=lambda: 0)
    sys.modules['rclpy'].time = sys.modules['rclpy.time']
    mod('rclpy.qos', qos_profile_sensor_data=None)
    mod('sensor_msgs')
    mod('sensor_msgs.msg', Image=object, CameraInfo=object)
    mod('std_msgs')
    mod('std_msgs.msg', String=StringMsg)
    mod('geometry_msgs')
    mod('geometry_msgs.msg', PointStamped=PointStamped)
    mod('cv_bridge', CvBridge=Bridge)
    mod('tf2_ros', Buffer=lambda: types.SimpleNamespace(
        lookup_transform=lambda *a, **k: 'tf'),
        TransformListener=lambda *a, **k: None, TransformException=Exception)
    mod('tf2_geometry_msgs', do_transform_point=lambda point, tf: point)


def make_frame(level=1.0):
    frame = np.full((480, 640, 3), TABLE, np.float32) * level
    for color, (u, v) in POSITIONS.items():          # plataformas pastel
        frame[v + 40:v + 80, u - 25:u + 25] = np.array(PLATE[color], np.float32) * level
    for color, (u, v) in POSITIONS.items():          # cubos
        frame[v - 13:v + 13, u - 13:u + 13] = np.array(CUBE[color], np.float32) * level
    return np.clip(frame, 0, 255).astype(np.uint8)


def run_detector(params, frame):
    install_stubs(params)
    for name in [m for m in sys.modules if m.startswith('robx7_vision')]:
        del sys.modules[name]
    from robx7_vision.color_detector import ColorDetector

    node = ColorDetector()
    node.image_callback(types.SimpleNamespace(
        header=types.SimpleNamespace(stamp=0), frame=frame))
    published = dict(node.pubs_by_topic()) if hasattr(node, 'pubs_by_topic') else dict(node.pubs)
    detections = json.loads(published['/vision/detections'].msgs[-1].data)
    return node, detections


@pytest.mark.skipif(REAL_ROS, reason='requiere ROS simulado')
def test_hsv_mode_detects_three_colors():
    node, dets = run_detector({}, make_frame(0.4))
    assert sorted(d['color'] for d in dets) == ['azul', 'rojo', 'verde']
    assert all('confianza' not in d for d in dets)
    assert node.classifier_mode == 'hsv'


@pytest.mark.skipif(REAL_ROS, reason='requiere ROS simulado')
def test_invalid_model_falls_back_to_hsv():
    node, dets = run_detector({'classifier': 'mlp', 'model_path': '/no/existe.npz'},
                              make_frame(0.4))
    assert node.classifier_mode == 'hsv'
    assert len(dets) == 3


@pytest.mark.skipif(REAL_ROS, reason='requiere ROS simulado')
def test_mlp_mode_detects_three_colors_and_ignores_platforms(tmp_path):
    pytest.importorskip('sklearn')
    sys.path.insert(0, os.path.dirname(__file__))
    from robx7_vision.train_classifier import train
    import test_classifier as tc

    root = str(tmp_path / 'ds')
    tc.make_dataset(root, scenes=100)
    train(root, seed=0, max_iter=150)
    model = os.path.join(root, 'model', 'model.npz')

    for level in (0.4, 1.0):
        node, dets = run_detector({'classifier': 'mlp', 'model_path': model},
                                  make_frame(level))
        assert node.classifier_mode == 'mlp'
        assert sorted(d['color'] for d in dets) == ['azul', 'rojo', 'verde'], level
        assert all(0.6 <= d['confianza'] <= 1.0 for d in dets)
        assert node.ai_frames == 1
