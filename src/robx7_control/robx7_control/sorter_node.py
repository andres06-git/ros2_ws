#!/usr/bin/env python3

import json
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from action_msgs.srv import CancelGoal

from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from sensor_msgs.msg import JointState
from std_msgs.msg import String, Float64MultiArray
from builtin_interfaces.msg import Duration

from robx7_control.kinematics import inverse_kinematics_oriented


class SorterExecutor(Node):
    """Clasificador con FSM, verificacion visual y recuperacion acotada."""

    ALLOWED_TRANSITIONS = {
        'HOME': {'DETECTAR', 'VERIFICAR', 'RECUPERACIÓN', 'FIN'},
        'DETECTAR': {'APROXIMAR', 'RECUPERACIÓN', 'FIN'},
        'APROXIMAR': {'TOMAR', 'RECUPERACIÓN'},
        'TOMAR': {'TRANSPORTAR', 'RECUPERACIÓN'},
        'TRANSPORTAR': {'SOLTAR', 'RECUPERACIÓN'},
        'SOLTAR': {'HOME', 'RECUPERACIÓN'},
        'VERIFICAR': {'DETECTAR', 'RECUPERACIÓN', 'FIN'},
        'RECUPERACIÓN': {'HOME', 'DETECTAR', 'VERIFICAR', 'FIN'},
        'FIN': set(),
    }

    def __init__(self):
        super().__init__('robx7_sorter')

        self.color_filter = str(
            self.declare_parameter('color_filter', 'rojo').value
        ).lower()
        if self.color_filter not in ('rojo', 'verde', 'azul', 'todos'):
            self.get_logger().warning(
                f'Filtro desconocido: {self.color_filter}. Se usara rojo.'
            )
            self.color_filter = 'rojo'

        self.destinations = {
            'rojo': -0.22,
            'verde': 0.00,
            'azul': 0.22,
        }
        self.target_colors = (
            set(self.destinations)
            if self.color_filter == 'todos'
            else {self.color_filter}
        )

        self.arm_joint_names = [
            'base_first_joint',
            'first_second_joint',
            'second_third_joint',
            'third_fourth_joint',
        ]

        # Estado de la FSM y estado de ejecucion.
        self.state = 'HOME'
        self.initialized = False
        self.busy = False
        self.faulted = False
        self.object_grasped = False  # Se asume agarre tras completar el cierre.

        self.current_positions = {}
        self.processed_colors = set()
        self.failed_colors = set()
        self.retry_counts = {color: 0 for color in self.destinations}
        self.max_recovery_retries = 1

        self.active_color = None
        self.sequence = []
        self.sequence_kind = None
        self.step_index = 0
        self.current_step = None

        self.step_start_time = 0.0
        self.step_duration = 0.65
        self.step_timeout = 4.0
        self.step_stable_count = 0
        self.max_joint_speed = 0.18
        self.min_step_duration = 0.45
        self.joint_tolerance = 0.025

        # Verificacion visual: el objeto debe aparecer cerca de su plataforma.
        self.verification_start_time = 0.0
        self.verification_timeout = 5.0
        self.verification_attempts = 0
        self.max_verification_attempts = 2
        self.verification_xy_tolerance = 0.07
        self.detection_timeout = 10.0
        self.detection_wait_start = time.monotonic()

        # Recuperacion diferida para fallos de planificacion/verificacion.
        self.recovery_action = None
        self.recovery_deadline = 0.0
        self.recovery_reason = ''

        self.run_start_time = time.monotonic()
        self.completed_at = {}

        self.arm_action_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/arm_trajectory_controller/follow_joint_trajectory'
        )

        self.arm_goal_handle = None
        self.arm_result_future = None
        self.arm_action_status = 'idle'
        self.arm_action_error = ''
        self.arm_goal_id = 0

        # Cancelacion de una trayectoria en curso (ver abort_sequence).
        # abort_pending guarda la solicitud mientras se espera la confirmacion
        # del controlador; durante ese tiempo no se envia ningun movimiento.
        self.abort_pending = None
        self.abort_deadline = 0.0
        self.abort_timeout = 5.0       # s maximos para confirmar la cancelacion
        self.abort_settle_time = 0.3   # s de espera tras la confirmacion
        self.server_wait_logged = 0.0
        self.gripper_publisher = self.create_publisher(
            Float64MultiArray,
            '/gripper_position_controller/commands',
            10
        )

        # Estado de la FSM para RViz. Transient local: quien se conecte
        # despues recibe el ultimo estado publicado.
        self.state_publisher = self.create_publisher(
            String,
            '/fsm/state',
            QoSProfile(
                depth=1,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                reliability=ReliabilityPolicy.RELIABLE,
            ),
        )

        self.joint_subscription = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )
        self.vision_subscription = self.create_subscription(
            String,
            '/vision/detections',
            self.detection_callback,
            10
        )

        self.timer = self.create_timer(0.05, self.control_loop)
        self.publish_state()

        self.get_logger().info(
            f'FSM iniciada en HOME. Filtro de color: {self.color_filter}.'
        )

    # ------------------------------------------------------------------
    # FSM
    # ------------------------------------------------------------------

    def publish_state(self):
        """Publica estado, objeto activo y resultados para RViz."""
        msg = String()
        msg.data = json.dumps({
            'state': self.state,
            'color': self.active_color,
            'ok': sorted(self.processed_colors),
            'failed': sorted(self.failed_colors),
        })
        self.state_publisher.publish(msg)

    def set_state(self, new_state, reason=''):
        if new_state == self.state:
            return True

        allowed = self.ALLOWED_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            self.get_logger().error(
                f'Transicion FSM no permitida: {self.state} -> {new_state}. '
                f'Motivo: {reason or "sin especificar"}'
            )
            return False

        previous = self.state
        self.state = new_state
        if new_state == 'DETECTAR':
            self.detection_wait_start = time.monotonic()
        self.publish_state()
        suffix = f' | {reason}' if reason else ''
        self.get_logger().info(
            f'[FSM] {previous} -> {new_state}{suffix}'
        )
        return True

    def all_targets_resolved(self):
        resolved = self.processed_colors | self.failed_colors
        return self.target_colors.issubset(resolved)

    def finish_if_resolved(self):
        if not self.all_targets_resolved():
            return

        if self.state != 'FIN':
            self.set_state('FIN', 'Todos los objetos objetivo tienen resultado.')

        elapsed = time.monotonic() - self.run_start_time
        successes = sorted(self.processed_colors & self.target_colors)
        failures = sorted(self.failed_colors & self.target_colors)

        self.get_logger().info('========== RESUMEN DE CLASIFICACION ==========')
        self.get_logger().info(
            f'Exitosos: {", ".join(successes) if successes else "ninguno"}'
        )
        self.get_logger().info(
            f'Fallidos: {", ".join(failures) if failures else "ninguno"}'
        )
        self.get_logger().info(f'Tiempo total: {elapsed:.2f} s')
        for color, duration in sorted(self.completed_at.items()):
            if color in self.target_colors:
                self.get_logger().info(
                    f'Tiempo hasta verificar {color}: {duration:.2f} s'
                )
        self.get_logger().info('===============================================')

    def return_to_detection_or_finish(self, reason=''):
        self.active_color = None
        self.recovery_action = None
        if self.all_targets_resolved():
            self.finish_if_resolved()
        else:
            self.set_state('DETECTAR', reason or 'Continuar con el siguiente objeto.')

    # ------------------------------------------------------------------
    # ROS callbacks / percepcion
    # ------------------------------------------------------------------

    def joint_state_callback(self, msg):
        for name, position in zip(msg.name, msg.position):
            self.current_positions[name] = position

    def send_arm_trajectory(self, positions, duration):
        """Envía una trayectoria articular mediante FollowJointTrajectory."""

        if not self.arm_action_client.server_is_ready():
            self.arm_action_status = 'failed'
            self.arm_action_error = (
                'El servidor FollowJointTrajectory no esta disponible.'
            )
            self.get_logger().error(self.arm_action_error)
            return

        self.arm_goal_id += 1
        goal_id = self.arm_goal_id

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.arm_joint_names)

        point = JointTrajectoryPoint()
        point.positions = list(positions)

        seconds = max(0.01, float(duration))
        whole_seconds = int(seconds)
        nanoseconds = int((seconds - whole_seconds) * 1_000_000_000)

        point.time_from_start = Duration(
            sec=whole_seconds,
            nanosec=nanoseconds,
        )

        goal.trajectory.points = [point]
        goal.goal_time_tolerance = Duration(sec=2, nanosec=0)

        self.arm_goal_handle = None
        self.arm_result_future = None
        self.arm_action_status = 'waiting'
        self.arm_action_error = ''

        future = self.arm_action_client.send_goal_async(goal)

        future.add_done_callback(
            lambda future, token=goal_id:
                self.arm_goal_response_callback(future, token)
        )

    def arm_goal_response_callback(self, future, goal_id):
        """Procesa la respuesta de aceptacion de una trayectoria."""

        try:
            goal_handle = future.result()
        except Exception as error:
            if goal_id == self.arm_goal_id:
                self.arm_action_status = 'failed'
                self.arm_action_error = str(error)
                self.get_logger().error(
                    f'Error al enviar trayectoria: {error}'
                )
            return

        # Si la FSM ya cancelo esta solicitud, cancelar tambien
        # el objetivo si el controlador acaba de aceptarlo.
        if goal_id != self.arm_goal_id:
            if goal_handle.accepted:
                goal_handle.cancel_goal_async()
            return

        if not goal_handle.accepted:
            self.arm_action_status = 'failed'
            self.arm_action_error = 'El controlador rechazo la trayectoria.'
            self.get_logger().error(self.arm_action_error)
            return

        self.arm_goal_handle = goal_handle
        self.arm_action_status = 'executing'

        self.get_logger().info(
            'Trayectoria articular aceptada por el controlador.'
        )

        self.arm_result_future = goal_handle.get_result_async()
        self.arm_result_future.add_done_callback(
            lambda future, token=goal_id:
                self.arm_result_callback(future, token)
        )

    def arm_result_callback(self, future, goal_id):
        """Procesa el resultado final de una trayectoria."""

        if goal_id != self.arm_goal_id:
            return

        try:
            response = future.result()
            result = response.result
        except Exception as error:
            self.arm_action_status = 'failed'
            self.arm_action_error = str(error)
            self.get_logger().error(
                f'Error al recibir resultado de trayectoria: {error}'
            )
            return

        if result.error_code == FollowJointTrajectory.Result.SUCCESSFUL:
            self.arm_action_status = 'succeeded'
            self.get_logger().info(
                'Trayectoria articular completada correctamente.'
            )
        else:
            self.arm_action_status = 'failed'
            self.arm_action_error = (
                f'Error del controlador: {result.error_string} '
                f'(codigo {result.error_code})'
            )
            self.get_logger().error(self.arm_action_error)

    def _parse_detections(self, msg):
        try:
            detections = json.loads(msg.data)
        except (json.JSONDecodeError, TypeError):
            self.get_logger().warning('Mensaje JSON de vision invalido.')
            return []
        return detections if isinstance(detections, list) else []

    def _coordinates(self, detection):
        try:
            if detection.get('frame_id') != 'base_link':
                return None
            x = float(detection['world_x'])
            y = float(detection['world_y'])
            z = float(detection['world_z'])
        except (KeyError, TypeError, ValueError):
            return None

        if not all(math.isfinite(value) for value in (x, y, z)):
            return None
        return x, y, z

    def _is_at_destination(self, color, detection):
        point = self._coordinates(detection)
        if point is None:
            return False

        x, y, z = point
        expected_y = self.destinations[color]
        return (
            abs(x - 0.62) <= self.verification_xy_tolerance
            and abs(y - expected_y) <= self.verification_xy_tolerance
            and 0.54 <= z <= 0.70
        )

    def detection_callback(self, msg):
        if self.faulted or self.busy or self.state == 'FIN':
            return

        detections = self._parse_detections(msg)

        if self.state == 'VERIFICAR':
            self.verify_active_object(detections)
            return

        if self.state != 'DETECTAR':
            return

        for detection in detections:
            if not isinstance(detection, dict):
                continue

            color = str(detection.get('color', '')).lower()
            if color not in self.target_colors:
                continue
            if color in self.processed_colors or color in self.failed_colors:
                continue

            point = self._coordinates(detection)
            if point is None:
                continue

            # Evita volver a recoger un objeto que ya estaba en su plataforma
            # al iniciar/reiniciar el nodo.
            if self._is_at_destination(color, detection):
                self.processed_colors.add(color)
                self.completed_at[color] = time.monotonic() - self.run_start_time
                self.get_logger().info(
                    f'[VERIFICAR] {color} ya se encuentra en su plataforma.'
                )
                continue

            if not all(
                name in self.current_positions
                for name in self.arm_joint_names
            ):
                self.get_logger().warning(
                    'Esperando estados de las articulaciones...'
                )
                return

            x, y, z = point
            self.plan_and_execute(color, x, y, z)
            return

        self.finish_if_resolved()

    def verify_active_object(self, detections):
        color = self.active_color
        if color is None:
            self.set_state('RECUPERACIÓN', 'No hay objeto activo para verificar.')
            self.recovery_action = 'verification_failed'
            self.recovery_deadline = time.monotonic()
            return

        for detection in detections:
            if not isinstance(detection, dict):
                continue
            if str(detection.get('color', '')).lower() != color:
                continue
            if self._is_at_destination(color, detection):
                self.processed_colors.add(color)
                self.completed_at[color] = time.monotonic() - self.run_start_time
                self.object_grasped = False
                self.get_logger().info(
                    f'[VERIFICAR] Correcto: cubo {color} detectado en su plataforma.'
                )
                self.return_to_detection_or_finish(
                    f'Cubo {color} verificado en destino.'
                )
                return

    # ------------------------------------------------------------------
    # Planificacion (se conservan la IK y las trayectorias que ya probaron)
    # ------------------------------------------------------------------

    @staticmethod
    def _append_joint_path(
        sequence, start, target, label, max_joint_step, fsm_state=None
    ):
        start = [float(value) for value in start]
        target = [float(value) for value in target]
        if len(start) != len(target) or not start:
            return

        max_delta = max(abs(a - b) for a, b in zip(start, target))
        if max_delta < 1.0e-6:
            return

        number_of_steps = max(1, math.ceil(max_delta / max_joint_step))
        for index in range(1, number_of_steps + 1):
            t = index / number_of_steps
            positions = [a + (b - a) * t for a, b in zip(start, target)]
            sequence.append({
                'type': 'arm',
                'name': f'{label} ({index}/{number_of_steps})',
                'target': positions,
                'fsm_state': fsm_state,
            })

    @staticmethod
    def _build_cartesian_path(
        start_pose, end_pose, number_of_steps, initial_joints
    ):
        path = [tuple(initial_joints)]
        previous_solution = tuple(initial_joints)

        for index in range(1, number_of_steps + 1):
            t = index / number_of_steps
            pose = [
                start + (end - start) * t
                for start, end in zip(start_pose, end_pose)
            ]

            solution = inverse_kinematics_oriented(
                pose[0], pose[1], pose[2], pose[3],
                seed=previous_solution,
            )
            if solution is None:
                return None

            solution = tuple(solution)
            path.append(solution)
            previous_solution = solution

        return path

    def planning_failure(self, color, reason):
        self.get_logger().error(f'[PLANIFICACION] {reason}')
        self.active_color = color
        self.retry_counts[color] += 1
        self.set_state('RECUPERACIÓN', reason)
        self.recovery_action = 'retry_detection'
        self.recovery_deadline = time.monotonic() + 0.75
        self.recovery_reason = reason

    def plan_and_execute(self, color, x, y, z):
        self.active_color = color

        destination_y = self.destinations[color]
        approach_pose = (x, y, z + 0.09, 2.0)
        grasp_pose = (x, y, z, 2.1)
        destination_approach_pose = (0.62, destination_y, 0.72, 1.8)
        place_pose = (0.62, destination_y, 0.62, 2.1)

        approach = inverse_kinematics_oriented(*approach_pose)
        if approach is None:
            self.planning_failure(color, f'IK sin solucion para aproximar a {color}.')
            return

        grasp = inverse_kinematics_oriented(*grasp_pose, seed=approach)
        if grasp is None:
            self.planning_failure(color, f'IK sin solucion para tomar {color}.')
            return

        destination_approach = inverse_kinematics_oriented(
            *destination_approach_pose, seed=approach
        )
        if destination_approach is None:
            self.planning_failure(color, f'IK sin solucion para destino de {color}.')
            return

        place = inverse_kinematics_oriented(
            *place_pose, seed=destination_approach
        )
        if place is None:
            self.planning_failure(color, f'IK sin solucion para depositar {color}.')
            return

        descent_path = self._build_cartesian_path(
            approach_pose, grasp_pose, 10, approach
        )
        transfer_path = self._build_cartesian_path(
            approach_pose, destination_approach_pose, 12, approach
        )
        if transfer_path is None:
            self.planning_failure(color, f'Traslado cartesiano no calculable para {color}.')
            return

        place_path = self._build_cartesian_path(
            destination_approach_pose, place_pose, 8, transfer_path[-1]
        )
        if descent_path is None or place_path is None:
            self.planning_failure(color, f'Trayectoria completa no calculable para {color}.')
            return

        sequence = []
        home = [0.0, 0.0, 0.0, 0.0]
        folded_at_base = [approach[0], 0.0, 0.0, 0.0]

        # APROXIMAR
        sequence.append({
            'type': 'gripper', 'name': 'Abrir gripper',
            'target': 0.0, 'fsm_state': 'APROXIMAR',
        })
        self._append_joint_path(
            sequence, home, folded_at_base,
            'Orientar base', 0.08, 'APROXIMAR'
        )
        self._append_joint_path(
            sequence, folded_at_base, approach,
            'Extender hacia el objeto', 0.10, 'APROXIMAR'
        )
        for index, joints in enumerate(descent_path[1:], start=1):
            sequence.append({
                'type': 'arm',
                'name': f'Descenso para tomar ({index}/10)',
                'target': list(joints),
                'fsm_state': 'APROXIMAR',
            })

        # TOMAR
        sequence.append({
            'type': 'gripper', 'name': 'Cerrar gripper',
            'target': 0.05, 'fsm_state': 'TOMAR',
        })
        for index, joints in enumerate(reversed(descent_path[:-1]), start=1):
            sequence.append({
                'type': 'arm',
                'name': f'Elevar cubo ({index}/10)',
                'target': list(joints),
                'fsm_state': 'TOMAR',
            })

        # TRANSPORTAR
        for index, joints in enumerate(transfer_path[1:], start=1):
            sequence.append({
                'type': 'arm',
                'name': f'Trasladar al destino ({index}/12)',
                'target': list(joints),
                'fsm_state': 'TRANSPORTAR',
            })
        for index, joints in enumerate(place_path[1:], start=1):
            sequence.append({
                'type': 'arm',
                'name': f'Depositar cubo ({index}/8)',
                'target': list(joints),
                'fsm_state': 'TRANSPORTAR',
            })

        # SOLTAR
        sequence.append({
            'type': 'gripper', 'name': 'Soltar cubo',
            'target': 0.0, 'fsm_state': 'SOLTAR',
        })
        for index, joints in enumerate(reversed(place_path[:-1]), start=1):
            sequence.append({
                'type': 'arm',
                'name': f'Retirar gripper ({index}/8)',
                'target': list(joints),
                'fsm_state': 'SOLTAR',
            })

        # HOME antes de verificar visualmente el destino.
        self._append_joint_path(
            sequence, transfer_path[-1], home,
            'Regresar a HOME', 0.10, 'HOME'
        )

        self.sequence = sequence
        self.sequence_kind = 'pick_place'
        self.busy = True
        self.step_index = 0
        self.object_grasped = False
        self.verification_attempts = 0

        self.get_logger().info(
            f'===== CICLO FSM: {color.upper()} ===== '
            f'Objeto base_link=({x:.3f}, {y:.3f}, {z:.3f})'
        )
        self.start_step()

    # ------------------------------------------------------------------
    # Ejecucion de pasos
    # ------------------------------------------------------------------

    def start_step(self):
        if self.step_index >= len(self.sequence):
            self.finish_sequence()
            return

        self.current_step = self.sequence[self.step_index]
        requested_state = self.current_step.get('fsm_state')
        if requested_state:
            if not self.set_state(
                requested_state, self.current_step.get('name', '')
            ):
                self.abort_sequence('Transicion de FSM no valida.')
                return

        self.step_start_time = time.monotonic()
        self.step_stable_count = 0

        self.get_logger().info(
            f'[{self.state}] Paso {self.step_index + 1}/{len(self.sequence)}: '
            f'{self.current_step["name"]}'
        )

        if self.current_step['type'] == 'arm':
            if not all(
                joint in self.current_positions
                for joint in self.arm_joint_names
            ):
                self.abort_sequence(
                    'No hay estados articulares para iniciar el movimiento.'
                )
                return

            self.step_start_positions = [
                self.current_positions[joint]
                for joint in self.arm_joint_names
            ]

            self.step_target_positions = list(
                self.current_step['target']
            )

            max_delta = max(
                abs(start - target)
                for start, target in zip(
                    self.step_start_positions,
                    self.step_target_positions,
                )
            )

            self.step_duration = max(
                self.min_step_duration,
                max_delta / self.max_joint_speed,
            )

            self.step_timeout = self.step_duration + 3.0

            # Enviar una unica trayectoria al controlador.
            self.send_arm_trajectory(
                self.step_target_positions,
                self.step_duration,
            )

        elif self.current_step['type'] == 'gripper':
            self.step_duration = 1.5
            self.step_timeout = 3.0

    def control_loop(self):
        now = time.monotonic()

        # Cancelacion en curso: no iniciar ningun movimiento hasta que el
        # controlador confirme que la trayectoria anterior ya no esta activa.
        if self.abort_pending is not None:
            self.check_pending_abort(now)
            return

        # Esperar al servidor de acciones antes de mover nada: los spawners
        # del launch arrancan en paralelo con este nodo.
        if (
            not self.initialized
            and not self.busy
            and not self.faulted
            and not self.arm_action_client.server_is_ready()
        ):
            if now - self.server_wait_logged >= 5.0:
                self.server_wait_logged = now
                self.get_logger().info(
                    'Esperando al servidor FollowJointTrajectory '
                    '(arm_trajectory_controller)...'
                )
            return

        # Estado inicial HOME: verificar articulaciones y, si hace falta,
        # mover a HOME antes de aceptar detecciones.
        if not self.initialized and not self.busy and not self.faulted:
            if not all(
                joint in self.current_positions
                for joint in self.arm_joint_names
            ):
                return

            current_arm = [
                self.current_positions[joint]
                for joint in self.arm_joint_names
            ]
            home = [0.0, 0.0, 0.0, 0.0]

            if max(abs(a - b) for a, b in zip(current_arm, home)) <= self.joint_tolerance:
                self.initialized = True
                self.set_state('DETECTAR', 'Robot confirmado en HOME.')
            else:
                self.sequence = []
                self._append_joint_path(
                    self.sequence, current_arm, home,
                    'Posicion inicial HOME', 0.10, 'HOME'
                )
                self.sequence_kind = 'initial_home'
                self.busy = True
                self.step_index = 0
                self.start_step()
            return

        # Recuperaciones diferidas por fallas de planificacion/verificacion.
        if self.state == 'RECUPERACIÓN' and not self.busy and not self.faulted:
            if self.recovery_action and now >= self.recovery_deadline:
                self.complete_waiting_recovery()
            return

        # Tiempo maximo de espera por detecciones en el estado DETECTAR.
        if (
            self.state == 'DETECTAR'
            and not self.busy
            and not self.faulted
            and now - self.detection_wait_start >= self.detection_timeout
        ):
            self.detection_timed_out()
            return

        # Verificacion visual posterior al deposito.
        if self.state == 'VERIFICAR' and not self.busy and not self.faulted:
            if now - self.verification_start_time >= self.verification_timeout:
                self.verification_failed()
            return

        if not self.busy or self.current_step is None or self.faulted:
            return

        elapsed = now - self.step_start_time

        if self.current_step['type'] == 'gripper':
            command = Float64MultiArray()
            command.data = [self.current_step['target']]
            self.gripper_publisher.publish(command)

            if elapsed >= self.step_duration:
                self.next_step()
            elif elapsed >= self.step_timeout:
                self.abort_sequence(
                    f'Tiempo agotado en: {self.current_step["name"]}'
                )
            return

                # Supervisar el resultado de FollowJointTrajectory.
        if self.arm_action_status == 'failed':
            reason = self.arm_action_error or 'Fallo en la trayectoria articular.'
            self.abort_sequence(reason)
            return

        # La solicitud sigue esperando aceptación o ejecutándose.
        if self.arm_action_status in ('waiting', 'executing'):
            if elapsed >= self.step_timeout:
                self.abort_sequence(
                    f'Tiempo agotado al ejecutar: {self.current_step["name"]}'
                )
            return

        # Estado inesperado: esperar hasta el límite de tiempo.
        if self.arm_action_status != 'succeeded':
            if elapsed >= self.step_timeout:
                self.abort_sequence(
                    'No se recibió confirmación de la trayectoria articular.'
                )
            return

        # El controlador terminó; comprobar que las articulaciones
        # realmente alcanzaron sus posiciones objetivo.
        reached = all(
            abs(
                self.current_positions.get(joint, float('inf')) - target
            ) < self.joint_tolerance
            for joint, target in zip(
                self.arm_joint_names,
                self.step_target_positions,
            )
        )

        if reached:
            self.step_stable_count += 1
        else:
            self.step_stable_count = 0

        # Exigir cuatro lecturas consecutivas dentro de la tolerancia.
        if self.step_stable_count >= 4:
            self.arm_goal_handle = None
            self.arm_result_future = None
            self.arm_action_status = 'idle'
            self.next_step()
            return

        if elapsed >= self.step_timeout:
            self.abort_sequence(
                f'El brazo no alcanzo la posicion objetivo: '
                f'{self.current_step["name"]}'
            )

    def next_step(self):
        if self.current_step and self.current_step['type'] == 'gripper':
            self.object_grasped = float(self.current_step['target']) > 0.0

        self.step_index += 1
        self.current_step = None
        self.start_step()

    def finish_sequence(self):
        kind = self.sequence_kind
        self.busy = False
        self.current_step = None
        self.sequence = []
        self.sequence_kind = None

        if kind == 'initial_home':
            self.initialized = True
            self.set_state('DETECTAR', 'Posicion HOME alcanzada.')
            return

        if kind == 'recovery_home':
            self.set_state('HOME', 'Retorno seguro a HOME completado.')
            color = self.active_color
            if color and self.retry_counts[color] <= self.max_recovery_retries:
                self.set_state('DETECTAR', 'Reintentar objeto tras recuperacion.')
            else:
                if color:
                    self.failed_colors.add(color)
                self.return_to_detection_or_finish(
                    'Limite de recuperacion alcanzado.'
                )
            return

        if kind == 'pick_place':
            self.verification_attempts = 0
            self.verification_start_time = time.monotonic()
            self.set_state(
                'VERIFICAR',
                'Robot en HOME; comprobar objeto en la plataforma.'
            )
            self.get_logger().info(
                f'Esperando confirmacion visual de {self.active_color} '
                f'en su plataforma (hasta {self.verification_timeout:.1f} s).'
            )
            return

    # ------------------------------------------------------------------
    # Recuperacion y verificacion
    # ------------------------------------------------------------------

    def complete_waiting_recovery(self):
        action = self.recovery_action
        color = self.active_color
        self.recovery_action = None

        if action == 'retry_detection':
            if color and self.retry_counts[color] <= self.max_recovery_retries:
                self.set_state('DETECTAR', 'Reintento de deteccion/planificacion.')
            else:
                if color:
                    self.failed_colors.add(color)
                    self.get_logger().error(
                        f'{color} marcado como fallido tras agotar reintentos.'
                    )
                self.return_to_detection_or_finish(
                    'Reintentos de planificacion agotados.'
                )
            return

        if action == 'verification_retry':
            self.set_state('VERIFICAR', 'Segundo intento de verificacion visual.')
            self.verification_start_time = time.monotonic()
            return

        if action == 'verification_failed':
            if color:
                self.failed_colors.add(color)
                self.get_logger().error(
                    f'No se pudo verificar visualmente el destino de {color}.'
                )
            self.return_to_detection_or_finish(
                'Objeto no confirmado en el destino.'
            )

    def detection_timed_out(self):
        pending = sorted(self.target_colors - self.processed_colors - self.failed_colors)
        if not pending:
            self.finish_if_resolved()
            return

        color = pending[0]
        self.active_color = color
        self.retry_counts[color] += 1
        self.set_state(
            'RECUPERACIÓN',
            f'No se detecto el objeto {color} durante {self.detection_timeout:.1f} s.'
        )
        self.recovery_action = 'retry_detection'
        self.recovery_deadline = time.monotonic() + 0.75

    def verification_failed(self):
        self.verification_attempts += 1
        if self.verification_attempts < self.max_verification_attempts:
            self.set_state(
                'RECUPERACIÓN',
                'No se observo el objeto en destino; repetir verificacion.'
            )
            self.recovery_action = 'verification_retry'
            self.recovery_deadline = time.monotonic() + 0.5
        else:
            color = self.active_color
            if color:
                self.retry_counts[color] += 1
            self.set_state(
                'RECUPERACIÓN',
                'Se agotaron los intentos de verificacion; reintentar objeto.'
            )
            self.recovery_action = 'retry_detection'
            self.recovery_deadline = time.monotonic() + 0.5

    def abort_sequence(self, reason):
        if self.abort_pending is not None:
            return  # ya hay una cancelacion en curso

        previous_sequence_kind = self.sequence_kind
        self.get_logger().error(f'[RECUPERACIÓN] Secuencia detenida: {reason}')
        self.busy = False
        self.current_step = None
        self.sequence = []
        self.sequence_kind = None

        # Invalidar callbacks pendientes de la trayectoria anterior.
        previous_goal_handle = self.arm_goal_handle
        previous_status = self.arm_action_status
        self.arm_goal_id += 1

        # Solicitar la cancelacion si el movimiento sigue activo. Es asincrona:
        # se conserva el future para esperar su confirmacion antes de enviar
        # cualquier trayectoria nueva.
        cancel_future = None
        cancel_failed = False
        goal_not_yet_accepted = False
        if previous_status in ('waiting', 'executing'):
            if previous_goal_handle is not None:
                try:
                    cancel_future = previous_goal_handle.cancel_goal_async()
                    self.get_logger().warning(
                        'Se solicito cancelar la trayectoria activa del brazo.'
                    )
                except Exception as error:
                    cancel_failed = True
                    self.get_logger().error(
                        f'No se pudo solicitar la cancelacion: {error}'
                    )
            else:
                # El controlador aun no responde la aceptacion. Si despues la
                # acepta, arm_goal_response_callback la cancela (id obsoleto).
                goal_not_yet_accepted = True

        self.arm_goal_handle = None
        self.arm_result_future = None
        self.arm_action_status = 'idle'

        if self.state != 'RECUPERACIÓN':
            self.set_state('RECUPERACIÓN', reason)

        if cancel_failed:
            self.faulted = True
            self.get_logger().error(
                'No se pudo cancelar la trayectoria activa. Robot detenido en '
                'RECUPERACIÓN; se requiere revision manual.'
            )
            return

        # Si el cierre del gripper ya termino, no mover el brazo a ciegas:
        # podria soltar un objeto que realmente sigue sujetando.
        if self.object_grasped:
            self.faulted = True
            self.get_logger().error(
                'Objeto posiblemente sujeto. Robot detenido en RECUPERACIÓN; '
                'se requiere inspeccion de Gazebo antes de reiniciar.'
            )
            return

        if previous_sequence_kind == 'recovery_home':
            self.faulted = True
            self.get_logger().error(
                'Fallo durante el retorno de recuperacion. Se requiere revision manual.'
            )
            return

        if not all(
            joint in self.current_positions
            for joint in self.arm_joint_names
        ):
            self.faulted = True
            self.get_logger().error(
                'Sin estados articulares; no es seguro intentar retorno a HOME.'
            )
            return

        if self.active_color:
            self.retry_counts[self.active_color] += 1

        if cancel_future is None and not goal_not_yet_accepted:
            # Nada activo que cancelar: recuperar de inmediato.
            self._start_recovery_home()
            return

        now = time.monotonic()
        self.abort_pending = {
            'future': cancel_future,
            # Sin future (goal aun sin aceptar) solo se espera el tiempo de
            # asentamiento; con future, desde que llegue la confirmacion.
            'confirmed_at': now if cancel_future is None else None,
        }
        self.abort_deadline = now + self.abort_timeout

    def check_pending_abort(self, now):
        """Espera la confirmacion de la cancelacion y luego recupera."""
        pending = self.abort_pending
        future = pending['future']

        if pending['confirmed_at'] is None:
            if not future.done():
                if now >= self.abort_deadline:
                    self._fault_unconfirmed_cancel(
                        f'sin respuesta tras {self.abort_timeout:.1f} s'
                    )
                return
            try:
                code = future.result().return_code
            except Exception as error:
                self._fault_unconfirmed_cancel(f'error: {error}')
                return
            if code == CancelGoal.Response.ERROR_REJECTED:
                self._fault_unconfirmed_cancel('el controlador la rechazo')
                return
            pending['confirmed_at'] = now
            self.get_logger().info(
                'Cancelacion confirmada por el controlador; recuperando.'
            )

        if now - pending['confirmed_at'] >= self.abort_settle_time:
            self.abort_pending = None
            self._start_recovery_home()

    def _fault_unconfirmed_cancel(self, detail):
        self.abort_pending = None
        self.faulted = True
        self.get_logger().error(
            f'No se pudo confirmar la cancelacion de la trayectoria ({detail}). '
            'Robot detenido en RECUPERACIÓN; se requiere revision manual.'
        )

    def _start_recovery_home(self):
        """Arma y arranca el retorno a HOME desde la pose articular actual."""
        current_arm = [
            self.current_positions[joint]
            for joint in self.arm_joint_names
        ]
        home = [0.0, 0.0, 0.0, 0.0]
        recovery_sequence = []
        self._append_joint_path(
            recovery_sequence,
            current_arm,
            home,
            'Retorno de recuperacion a HOME',
            0.08,
            'RECUPERACIÓN',
        )

        if not recovery_sequence:
            self.set_state('HOME', 'El robot ya estaba en HOME.')
            color = self.active_color
            if color and self.retry_counts[color] <= self.max_recovery_retries:
                self.set_state('DETECTAR', 'Reintentar despues de recuperacion.')
            else:
                if color:
                    self.failed_colors.add(color)
                self.return_to_detection_or_finish('Recuperacion sin movimiento.')
            return

        self.sequence = recovery_sequence
        self.sequence_kind = 'recovery_home'
        self.busy = True
        self.step_index = 0
        self.start_step()


def main(args=None):
    rclpy.init(args=args)
    node = SorterExecutor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()