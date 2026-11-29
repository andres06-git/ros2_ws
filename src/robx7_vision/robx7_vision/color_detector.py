#!/usr/bin/env python3

import json
import time

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from geometry_msgs.msg import PointStamped

from cv_bridge import CvBridge

from robx7_vision.classifier import (
    MlpClassifier, candidates_from_mask, classify_candidates,
)

from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_point


def default_model_path():
    """Modelo empaquetado: <share>/robx7_vision/model/model.npz ('' si no existe)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        import os
        path = os.path.join(get_package_share_directory('robx7_vision'), 'model', 'model.npz')
        return path if os.path.isfile(path) else ''
    except Exception:  # noqa: BLE001
        return ''


class ColorDetector(Node):

    def __init__(self):
        super().__init__('robx7_color_detector')

        self.bridge = CvBridge()

        # Configuracion TF2
        self.target_frame = 'base_link'
        self.camera_frame = 'camera_optical_frame'

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        self.last_tf_warning = 0.0

        # Suscripcion a la camara
        self.image_sub = self.create_subscription(
            Image,
            '/camera/image',
            self.image_callback,
            qos_profile_sensor_data
        )

        # Suscripcion a la calibracion de la camara
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera_info',
            self.camera_info_callback,
            qos_profile_sensor_data
        )

        # Publicador de imagen anotada
        self.image_pub = self.create_publisher(
            Image,
            '/vision/detection_image',
            10
        )

        # Publicador de detecciones
        self.detection_pub = self.create_publisher(
            String,
            '/vision/detections',
            10
        )

        # Rangos HSV. Los cubos son de color puro (S alta); las plataformas
        # de destino son tonos suaves (S ~ 128), asi que S_MIN las excluye y un
        # cubo depositado sobre su plataforma no se fusiona con ella.
        S_MIN = 180

        # Rangos HSV
        self.color_ranges = {
            'rojo': [
                (np.array([0, S_MIN, 80]), np.array([10, 255, 255])),
                (np.array([170, S_MIN, 80]), np.array([180, 255, 255]))
            ],

            'verde': [
                (np.array([35, S_MIN, 60]), np.array([85, 255, 255]))
            ],

            'azul': [
                (np.array([90, S_MIN, 60]), np.array([135, 255, 255]))
            ]
        }

        # Valores iniciales de calibracion.
        # Se actualizaran al recibir camera_info.
        self.fx = 467.742729
        self.fy = 467.742691
        self.cx = 320.0
        self.cy = 240.0

        # Posicion de la camara y plano conocido de los objetos.
        self.camera_z = 1.8
        self.object_plane_z = 0.61

        self.camera_info_received = False
        self.last_log_time = 0.0

        # Metodo de clasificacion: 'hsv' (clasico) o 'mlp' (red neuronal).
        # En modo mlp, una etapa clasica propone candidatos (saturacion alta) y
        # la red decide el color. Si el modelo no carga se vuelve a 'hsv'.
        self.classifier_mode = str(
            self.declare_parameter('classifier', 'hsv').value).lower()
        model_path = str(self.declare_parameter('model_path', '').value)
        if self.classifier_mode == 'mlp' and not model_path:
            model_path = default_model_path()
        self.min_confidence = float(
            self.declare_parameter('min_confidence', 0.6).value)
        self.net = None
        if self.classifier_mode == 'mlp':
            try:
                self.net = MlpClassifier.load(model_path)
                self.get_logger().info(f'Clasificador IA (MLP) cargado: {model_path}')
            except Exception as error:  # noqa: BLE001
                self.get_logger().error(
                    f'No se pudo cargar el modelo "{model_path}": {error}. '
                    'Se usa HSV.')
                self.classifier_mode = 'hsv'
        self.ai_ms_total = 0.0
        self.ai_frames = 0

        self.get_logger().info(
            'Detector de colores iniciado con TF2.'
        )

        self.get_logger().info(
            'Esperando imagenes de /camera/image y calibracion.'
        )

    def camera_info_callback(self, msg):

        if len(msg.k) < 9:
            return

        fx = float(msg.k[0])
        fy = float(msg.k[4])
        cx = float(msg.k[2])
        cy = float(msg.k[5])

        if fx <= 0.0 or fy <= 0.0:
            return

        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy

        if not self.camera_info_received:
            self.camera_info_received = True

            self.get_logger().info(
                f'Calibracion recibida: '
                f'fx={self.fx:.3f}, fy={self.fy:.3f}, '
                f'cx={self.cx:.3f}, cy={self.cy:.3f}'
            )

    def _add_detection(
        self, frame, color, center_x, center_y, area, bbox,
        msg, camera_to_world, depth, detections, confidence=None
    ):
        """Dibuja la deteccion y, si hay TF2, la agrega en base_link."""
        x, y, w, h = bbox

        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
        cv2.circle(frame, (center_x, center_y), 5, (255, 255, 255), -1)
        cv2.putText(
            frame,
            f'{color} ({center_x}, {center_y})',
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

        # No publicar coordenadas sin TF2 disponible.
        if camera_to_world is None:
            return

        # Centro del objeto en coordenadas del sistema optico de la camara.
        point_camera = PointStamped()
        point_camera.header.stamp = msg.header.stamp
        point_camera.header.frame_id = self.camera_frame
        point_camera.point.x = (center_x - self.cx) * depth / self.fx
        point_camera.point.y = (center_y - self.cy) * depth / self.fy
        point_camera.point.z = depth

        # Transformar el punto al marco de referencia del robot mediante TF2.
        point_world = do_transform_point(point_camera, camera_to_world)

        detection = {
            'color': color,
            'center_x': center_x,
            'center_y': center_y,
            'frame_id': self.target_frame,
            'world_x': round(point_world.point.x, 4),
            'world_y': round(point_world.point.y, 4),
            'world_z': round(point_world.point.z, 4),
            'area': float(round(area, 2))
        }
        if confidence is not None:
            detection['confianza'] = confidence

        detections.append(detection)

    def image_callback(self, msg):

        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            hsv = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2HSV
            )

            detections = []

            # Obtener transformacion de la camara al mundo.
            try:
                camera_to_world = self.tf_buffer.lookup_transform(
                    self.target_frame,
                    self.camera_frame,
                    rclpy.time.Time()
                )

            except TransformException as error:

                current_time = time.monotonic()

                if current_time - self.last_tf_warning >= 3.0:
                    self.get_logger().warning(
                        f'Esperando transformacion TF2: {error}'
                    )
                    self.last_tf_warning = current_time

                camera_to_world = None

            # Profundidad estimada para el plano de los cubos.
            depth = self.camera_z - self.object_plane_z

            debug_stats = []

            # Modo IA: una etapa clasica propone candidatos y la red decide el
            # color. En modo HSV se recorre cada rango de color como siempre.
            color_items = list(self.color_ranges.items())
            if self.classifier_mode == 'mlp':
                color_items = []
                started = time.perf_counter()
                accepted = classify_candidates(
                    frame, self.net, self.min_confidence
                )
                self.ai_ms_total += (time.perf_counter() - started) * 1000.0
                self.ai_frames += 1
                for found in accepted:
                    self._add_detection(
                        frame, found['color'],
                        found['center_x'], found['center_y'],
                        found['area'], found['bbox'],
                        msg, camera_to_world, depth, detections,
                        found['confianza']
                    )
                debug_stats.append(f'IA: aceptados={len(accepted)}')

            for color, ranges in color_items:

                mask = np.zeros(
                    hsv.shape[:2],
                    dtype=np.uint8
                )

                for lower, upper in ranges:

                    partial_mask = cv2.inRange(
                        hsv,
                        lower,
                        upper
                    )

                    mask = cv2.bitwise_or(
                        mask,
                        partial_mask
                    )

                # Reduccion de ruido.
                kernel = np.ones((5, 5), np.uint8)

                mask = cv2.morphologyEx(
                    mask,
                    cv2.MORPH_OPEN,
                    kernel
                )

                mask = cv2.morphologyEx(
                    mask,
                    cv2.MORPH_CLOSE,
                    kernel
                )

                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                objects = []

                for contour in contours:
                    area = round(cv2.contourArea(contour), 1)
                    x, y, w, h = cv2.boundingRect(contour)

                    objects.append({
                        'area': area,
                        'bbox': (x, y, w, h)
                    })

                debug_stats.append(
                    f'{color}: pixeles={cv2.countNonZero(mask)}, '
                    f'objetos={objects}'
                )

                for found in candidates_from_mask(mask):
                    self._add_detection(
                        frame, color,
                        found['center_x'], found['center_y'],
                        found['area'], found['bbox'],
                        msg, camera_to_world, depth, detections
                    )

            # Publicar detecciones.
            result_msg = String()

            result_msg.data = json.dumps(detections)

            self.detection_pub.publish(result_msg)

            # Publicar imagen anotada.
            output_msg = self.bridge.cv2_to_imgmsg(
                frame,
                encoding='bgr8'
            )

            output_msg.header = msg.header

            self.image_pub.publish(output_msg)

            # Registro periodico.
            current_time = time.monotonic()

            if current_time - self.last_log_time >= 2.0:

                self.get_logger().info(
                    f'DIAGNOSTICO {self.classifier_mode.upper()}: {debug_stats}'
                )

                self.get_logger().info(
                    f'Objetos detectados mediante TF2: {detections}'
                )

                if self.ai_frames:
                    self.get_logger().info(
                        f'IA: {self.ai_ms_total / self.ai_frames:.2f} ms por '
                        f'imagen en {self.ai_frames} imagenes'
                    )

                self.last_log_time = current_time

        except Exception as error:

            self.get_logger().error(
                f'Error procesando imagen: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = ColorDetector()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()