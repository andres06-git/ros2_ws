#!/usr/bin/env python3
"""Publica marcadores de RViz: cubos detectados y estado de la FSM.

Entradas:
    /vision/detections  (std_msgs/String, JSON)  detector de color
    /fsm/state          (std_msgs/String, JSON)  nodo sorter_node
Salida:
    /robx7/markers      (visualization_msgs/MarkerArray), marco base_link
"""

import time

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from robx7_control.marker_logic import (
    CLASS_RGB,
    DEFAULT_STATE,
    parse_detections,
    parse_state,
    state_rgb,
    state_text,
)

FRAME = 'base_link'
CUBE_SIZE = 0.06          # lado del cubo real, en metros
DETECTION_MAX_AGE = 1.0   # s sin detecciones antes de ocultar los cubos
FSM_TEXT_POSITION = (0.75, 0.0, 1.0)


class RvizMarkers(Node):

    def __init__(self):
        super().__init__('robx7_rviz_markers')

        self.detections = []
        self.detections_time = 0.0
        self.state_info = dict(DEFAULT_STATE)

        self.publisher = self.create_publisher(
            MarkerArray, '/robx7/markers', 10
        )
        self.create_subscription(
            String, '/vision/detections', self.on_detections, 10
        )

        # El estado se publica con durabilidad transient local para que un
        # nodo que arranca despues reciba igualmente el ultimo estado.
        state_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(
            String, '/fsm/state', self.on_state, state_qos
        )

        self.create_timer(0.1, self.publish_markers)
        self.get_logger().info('Marcadores de RViz en /robx7/markers.')

    def on_detections(self, msg):
        self.detections = parse_detections(msg.data, FRAME)
        self.detections_time = time.monotonic()

    def on_state(self, msg):
        info = parse_state(msg.data)
        if info is not None:
            self.state_info = info

    def _base_marker(self, namespace, marker_id, marker_type):
        marker = Marker()
        marker.header.frame_id = FRAME
        # Sello 0: RViz usa la transformada mas reciente disponible.
        marker.ns = namespace
        marker.id = marker_id
        marker.type = marker_type
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        return marker

    def publish_markers(self):
        array = MarkerArray()
        fresh = (time.monotonic() - self.detections_time) < DETECTION_MAX_AGE

        if fresh:
            lifetime = Duration(seconds=0.5).to_msg()
            for det in self.detections:
                red, green, blue = CLASS_RGB[det['color']]

                cube = self._base_marker('objetos', det['marker_id'], Marker.CUBE)
                cube.pose.position.x = det['x']
                cube.pose.position.y = det['y']
                cube.pose.position.z = det['z']
                cube.scale.x = cube.scale.y = cube.scale.z = CUBE_SIZE
                cube.color.r, cube.color.g, cube.color.b = red, green, blue
                cube.color.a = 0.9
                cube.lifetime = lifetime
                array.markers.append(cube)

                label = self._base_marker(
                    'etiquetas', det['marker_id'], Marker.TEXT_VIEW_FACING
                )
                label.pose.position.x = det['x']
                label.pose.position.y = det['y']
                label.pose.position.z = det['z'] + 0.07
                label.scale.z = 0.04
                label.color.r = label.color.g = label.color.b = 1.0
                label.color.a = 1.0
                label.text = det['color']
                label.lifetime = lifetime
                array.markers.append(label)

        status = self._base_marker('fsm', 0, Marker.TEXT_VIEW_FACING)
        (status.pose.position.x,
         status.pose.position.y,
         status.pose.position.z) = FSM_TEXT_POSITION
        status.scale.z = 0.07
        (status.color.r,
         status.color.g,
         status.color.b) = state_rgb(self.state_info['state'])
        status.color.a = 1.0
        status.text = state_text(self.state_info)
        array.markers.append(status)

        self.publisher.publish(array)


def main(args=None):
    rclpy.init(args=args)
    node = RvizMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()