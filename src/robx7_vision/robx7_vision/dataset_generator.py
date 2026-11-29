#!/usr/bin/env python3
"""Genera escenas aleatorias en Gazebo y guarda imagenes etiquetadas.

Requiere Gazebo corriendo con un mundo que tenga los cubos (ver generate_world)
y el puente de /camera/image activo. No necesita el sorter ni el detector.

Parametros principales:
    mode          'dataset' (guarda imagenes) o 'scene_only' (solo coloca una
                  escena aleatoria y termina; sirve para probar el sorter).
    num_scenes    cantidad de escenas del dataset.
    output_dir    carpeta de salida.
    per_color     cubos por color presentes en el mundo (2 por defecto).
    seed          semilla (reproducible).

Salida (mode=dataset):
    output_dir/images/scene_0001.png      imagen completa
    output_dir/labels.jsonl               una linea por escena (cajas, poses, luz)
    output_dir/crops/<clase>/*.png        recortes de crop_px x crop_px;
                                          clases: rojo, verde, azul, fondo
"""

import json
import os
import random
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import Image
from std_msgs.msg import String

from robx7_vision import scene_logic as sl


class DatasetGenerator(Node):

    def __init__(self):
        super().__init__('dataset_generator')

        self.mode = str(self.declare_parameter('mode', 'dataset').value)
        self.num_scenes = int(self.declare_parameter('num_scenes', 100).value)
        self.output_dir = str(self.declare_parameter(
            'output_dir', os.path.expanduser('~/robx7_dataset')).value)
        self.per_color = int(self.declare_parameter('per_color', 2).value)
        self.seed = int(self.declare_parameter('seed', 0).value)
        if self.seed < 0:                       # -1: escena distinta en cada arranque
            self.seed = int(time.time()) % 1000000
        # keep_alive: tras colocar la escena el nodo sigue vivo (para que
        # /scene/ready llegue tambien a quien arranque despues).
        self.keep_alive = bool(self.declare_parameter('keep_alive', False).value)
        self.world = str(self.declare_parameter('world', sl.WORLD_NAME).value)
        self.settle_time = float(self.declare_parameter('settle_time', 1.0).value)
        self.crop_px = int(self.declare_parameter('crop_px', 48).value)
        self.vary_light = bool(self.declare_parameter('vary_light', True).value)
        default_yaw = 45.0 if self.mode == 'dataset' else 10.0
        self.yaw_max = float(self.declare_parameter('yaw_max_deg', default_yaw).value)

        self.rng = random.Random(self.seed)
        self.light_applied = False
        self.max_consecutive_failures = 10
        self.controller = sl.SceneController(world=self.world)
        self.reachable = sl.make_reach_check()
        self.all_names = sl.all_cube_names(self.per_color)

        self.ready_pub = self.create_publisher(
            String, '/scene/ready',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.bridge = CvBridge()
        self.frame = None
        self.frame_count = 0
        self.create_subscription(
            Image, '/camera/image', self.on_image, qos_profile_sensor_data
        )

    def on_image(self, msg):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.frame_count += 1
        except Exception as error:  # noqa: BLE001
            self.get_logger().warning(f'Imagen no convertible: {error}')

    # -- utilidades -----------------------------------------------------
    def wait(self, seconds):
        end = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_new_frames(self, count=3, timeout=10.0):
        target = self.frame_count + count
        end = time.monotonic() + timeout
        while rclpy.ok() and self.frame_count < target:
            if time.monotonic() > end:
                return False
            rclpy.spin_once(self, timeout_sec=0.05)
        return True

    def mean_brightness(self):
        self.wait_new_frames(3)
        return float(self.frame.mean())

    def light_self_test(self):
        """Comprueba que cambiar la luz cambia de verdad la imagen de la camara."""
        values = {}
        for level in (1.0, 0.05):
            light = {'diffuse': (level,) * 3, 'direction': (0.0, 0.0, -1.0), 'level': level}
            ok, out = self.controller.set_light(light)
            if not ok:
                self.get_logger().error(f'Autoprueba de luz: el comando fallo: {out}')
                return False
            self.wait(self.settle_time)
            values[level] = self.mean_brightness()
        spread = values[1.0] - values[0.05]
        self.get_logger().info(
            f'Autoprueba de luz: brillo {values[0.05]:.1f} (oscuro) -> {values[1.0]:.1f} (claro)'
        )
        if spread < 15.0:
            self.get_logger().error(
                'La luz no cambia el brillo de la imagen: el dataset saldria con '
                'iluminacion fija. Se detiene.'
            )
            return False
        return True

    def build_scene(self):
        colors = sl.random_colors(self.rng, per_color_max=self.per_color)
        return sl.sample_scene_retry(
            self.rng, colors, reachable=self.reachable, yaw_max_deg=self.yaw_max
        )

    def apply(self, objects, light=None):
        failures = self.controller.apply_scene(objects, self.all_names)
        self.light_applied = False
        if light is not None:
            self.light_applied, out = self.controller.set_light(light)
            if not self.light_applied:
                self.get_logger().warning(
                    f'No se pudo cambiar la luz en esta escena: {out}'
                )
        for name, out in failures:
            self.get_logger().error(f'set_pose fallo para {name}: {out}')
        return not failures

    def crop(self, frame, x, y, z):
        u, v = sl.project(x, y, z)
        half = self.crop_px // 2
        u0, v0 = int(round(u)) - half, int(round(v)) - half
        if u0 < 0 or v0 < 0 or u0 + self.crop_px > sl.IMG_W or v0 + self.crop_px > sl.IMG_H:
            return None
        return frame[v0:v0 + self.crop_px, u0:u0 + self.crop_px]

    def background_points(self, objects, count=2):
        points = [(x, y, 0.59) for x, y in sl.DESTINATIONS.values()]
        for _ in range(count * 20):
            if len(points) >= 3 + count:
                break
            x, y = self.rng.uniform(0.30, 0.55), self.rng.uniform(-0.35, 0.35)
            if all(((x - o['x']) ** 2 + (y - o['y']) ** 2) ** 0.5 > 0.10 for o in objects):
                points.append((x, y, sl.TABLE_TOP))
        return points

    # -- ejecucion ------------------------------------------------------
    def run(self):
        self.get_logger().info('Esperando imagenes de /camera/image ...')
        if not self.wait_new_frames(2, timeout=30.0):
            self.get_logger().error('No llegan imagenes. Revisa el puente de la camara.')
            return 1

        if self.mode == 'scene_only':
            objects = self.build_scene()
            ok = self.apply(objects)
            self.get_logger().info(
                f'Escena colocada (semilla {self.seed}): ' + ', '.join(
                    f'{o["name"]}({o["x"]:.3f}, {o["y"]:.3f})' for o in objects)
            )
            if not ok:
                return 1
            self.wait(self.settle_time)          # que los cubos terminen de asentarse
            self.wait_new_frames(3)
            msg = String()
            msg.data = json.dumps({'seed': self.seed, 'objects': [
                {'name': o['name'], 'color': o['color'],
                 'x': round(o['x'], 3), 'y': round(o['y'], 3)} for o in objects]})
            self.ready_pub.publish(msg)
            self.get_logger().info('Escena lista (/scene/ready).')
            while self.keep_alive and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.5)
            return 0

        if self.vary_light and not self.light_self_test():
            return 1

        for sub in ('images',):
            os.makedirs(os.path.join(self.output_dir, sub), exist_ok=True)
        for cls in (*sl.COLORS, 'fondo'):
            os.makedirs(os.path.join(self.output_dir, 'crops', cls), exist_ok=True)
        labels_path = os.path.join(self.output_dir, 'labels.jsonl')

        saved = 0
        consecutive_failures = 0
        with open(labels_path, 'a', encoding='utf-8') as labels:
            for index in range(1, self.num_scenes + 1):
                if not rclpy.ok():
                    break
                objects = self.build_scene()
                light = sl.sample_light(self.rng) if self.vary_light else None
                if not self.apply(objects, light):
                    consecutive_failures += 1
                    self.get_logger().error('Escena omitida por errores de Gazebo.')
                    if consecutive_failures >= self.max_consecutive_failures:
                        self.get_logger().error(
                            f'{consecutive_failures} escenas seguidas con error: '
                            'se detiene. Revisa que Gazebo responda.'
                        )
                        return 1
                    continue
                consecutive_failures = 0
                self.wait(self.settle_time)
                if not self.wait_new_frames(3):
                    self.get_logger().error('Sin imagen nueva; escena omitida.')
                    continue

                frame = self.frame.copy()
                stem = f'scene_{index:04d}'
                cv2.imwrite(os.path.join(self.output_dir, 'images', stem + '.png'), frame)

                record = {
                    'image': f'images/{stem}.png',
                    'light': self.light_applied and light and {
                        'level': round(light['level'], 3),
                        'diffuse': [round(c, 3) for c in light['diffuse']],
                        'brillo_imagen': round(float(frame.mean()), 1),
                    },
                    'objects': [],
                }
                for k, obj in enumerate(objects):
                    bbox = sl.cube_bbox(obj['x'], obj['y'], obj['yaw'])
                    record['objects'].append({
                        'color': obj['color'], 'x': round(obj['x'], 4),
                        'y': round(obj['y'], 4), 'yaw': round(obj['yaw'], 4),
                        'bbox': [round(v, 1) for v in bbox],
                    })
                    patch = self.crop(frame, obj['x'], obj['y'], sl.CUBE_Z + sl.CUBE_SIZE / 2)
                    if patch is not None:
                        cv2.imwrite(os.path.join(
                            self.output_dir, 'crops', obj['color'], f'{stem}_{k}.png'), patch)
                for k, (x, y, z) in enumerate(self.background_points(objects)):
                    patch = self.crop(frame, x, y, z)
                    if patch is not None:
                        cv2.imwrite(os.path.join(
                            self.output_dir, 'crops', 'fondo', f'{stem}_{k}.png'), patch)

                labels.write(json.dumps(record, ensure_ascii=False) + '\n')
                labels.flush()
                saved += 1
                if index % 10 == 0:
                    self.get_logger().info(f'{index}/{self.num_scenes} escenas')

        self.get_logger().info(f'Listo: {saved} escenas en {self.output_dir}')
        return 0


def main(args=None):
    rclpy.init(args=args)
    node = DatasetGenerator()
    code = 1
    try:
        code = node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
