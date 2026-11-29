"""Pruebas de cancelacion y recuperacion del sorter_node con un servidor de
acciones simulado. No necesitan Gazebo: si ROS 2 no esta instalado se usan
modulos de reemplazo minimos; con ROS 2 se usa el rclpy real."""

import sys
import types

try:
    import rclpy  # noqa: F401
    REAL_ROS = True
except ImportError:
    REAL_ROS = False


def _install_stubs():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class Pub:
        def publish(self, msg):
            pass

    class Log:
        def info(self, *a, **k):
            pass
        warning = error = info

    class Param:
        def __init__(self, value):
            self.value = value

    class Node:
        def __init__(self, name):
            pass

        def declare_parameter(self, name, default):
            return Param(default)

        def get_logger(self):
            return Log()

        def create_publisher(self, *a, **k):
            return Pub()

        def create_subscription(self, *a, **k):
            return None

        def create_timer(self, *a, **k):
            return None

    class Msg:
        def __init__(self):
            self.data = None

    class Duration:
        def __init__(self, sec=0, nanosec=0):
            self.sec, self.nanosec = sec, nanosec

    class Point:
        def __init__(self):
            self.positions = []
            self.time_from_start = None

    class FakeGoal:
        def __init__(self):
            self.trajectory = types.SimpleNamespace(joint_names=[], points=[])
            self.goal_time_tolerance = None

    class FollowJointTrajectory:
        Goal = FakeGoal
        Result = types.SimpleNamespace(SUCCESSFUL=0)

    class CancelResponse:
        ERROR_NONE, ERROR_REJECTED, ERROR_UNKNOWN_GOAL_ID, ERROR_GOAL_TERMINATED = 0, 1, 2, 3

    mod('rclpy')
    mod('rclpy.node', Node=Node)
    mod('rclpy.action', ActionClient=lambda *a, **k: None)
    mod('rclpy.qos', QoSProfile=lambda **k: None,
        DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
        ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1))
    mod('sensor_msgs')
    mod('sensor_msgs.msg', JointState=object)
    mod('std_msgs')
    mod('std_msgs.msg', String=Msg, Float64MultiArray=Msg)
    mod('builtin_interfaces')
    mod('builtin_interfaces.msg', Duration=Duration)
    mod('control_msgs')
    mod('control_msgs.action', FollowJointTrajectory=FollowJointTrajectory)
    mod('trajectory_msgs')
    mod('trajectory_msgs.msg', JointTrajectoryPoint=Point)
    mod('action_msgs')
    mod('action_msgs.srv', CancelGoal=types.SimpleNamespace(Response=CancelResponse))


if not REAL_ROS:
    _install_stubs()

from robx7_control import sorter_node  # noqa: E402
from robx7_control.sorter_node import SorterExecutor  # noqa: E402

JOINTS = ['base_first_joint', 'first_second_joint',
          'second_third_joint', 'third_fourth_joint']


class FakeFuture:
    def __init__(self, result=None):
        self._result = result
        self._done = result is not None
        self.callbacks = []

    def done(self):
        return self._done

    def result(self):
        return self._result

    def set_result(self, value):
        self._result, self._done = value, True

    def add_done_callback(self, callback):
        self.callbacks.append(callback)


class FakeHandle:
    def __init__(self):
        self.cancel_requests = 0
        self.cancel_future = FakeFuture()

    def cancel_goal_async(self):
        self.cancel_requests += 1
        return self.cancel_future


class FakeClient:
    def __init__(self, ready=True):
        self.ready = ready
        self.sent = []

    def server_is_ready(self):
        return self.ready

    def send_goal_async(self, goal):
        self.sent.append(goal)
        return FakeFuture()


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make_node(clock, ready=True):
    if REAL_ROS:
        if not rclpy.ok():
            rclpy.init()
    node = SorterExecutor()
    node.arm_action_client = FakeClient(ready)
    node.current_positions = dict(zip(JOINTS, [0.5, -0.4, 0.3, 0.2]))
    node.initialized = True
    node.state = 'TRANSPORTAR'
    node.active_color = 'rojo'
    return node


def start_motion(node, status='executing'):
    """Deja al nodo a mitad de un paso de brazo con un goal activo."""
    handle = FakeHandle()
    node.arm_goal_handle = handle if status == 'executing' else None
    node.arm_action_status = status
    node.busy = True
    node.sequence_kind = 'pick_place'
    node.sequence = [{'type': 'arm', 'name': 'x', 'target': [0.0] * 4,
                      'fsm_state': None}]
    node.current_step = node.sequence[0]
    return handle


def run_with_clock(test):
    clock = Clock()
    original = sorter_node.time.monotonic
    sorter_node.time.monotonic = clock
    try:
        test(clock)
    finally:
        sorter_node.time.monotonic = original


def test_recovery_waits_for_cancel_confirmation():
    def body(clock):
        node = make_node(clock)
        handle = start_motion(node)
        node.abort_sequence('prueba')

        assert handle.cancel_requests == 1
        assert node.abort_pending is not None
        assert node.arm_action_client.sent == []

        for _ in range(5):               # sin confirmacion: no se mueve nada
            clock.now += 0.5
            node.control_loop()
        assert node.arm_action_client.sent == []

        handle.cancel_future.set_result(
            types.SimpleNamespace(return_code=0))
        node.control_loop()              # confirmada, aun en asentamiento
        assert node.arm_action_client.sent == []

        clock.now += node.abort_settle_time + 0.01
        node.control_loop()
        assert node.abort_pending is None
        assert len(node.arm_action_client.sent) == 1
        assert node.sequence_kind == 'recovery_home' and node.busy
        assert node.retry_counts['rojo'] == 1
    run_with_clock(body)


def test_unconfirmed_cancel_faults_without_moving():
    def body(clock):
        node = make_node(clock)
        start_motion(node)
        node.abort_sequence('prueba')
        clock.now += node.abort_timeout + 0.1
        node.control_loop()
        assert node.faulted and node.abort_pending is None
        assert node.arm_action_client.sent == []
    run_with_clock(body)


def test_rejected_cancel_faults():
    def body(clock):
        node = make_node(clock)
        handle = start_motion(node)
        node.abort_sequence('prueba')
        handle.cancel_future.set_result(types.SimpleNamespace(return_code=1))
        node.control_loop()
        assert node.faulted and node.arm_action_client.sent == []
    run_with_clock(body)


def test_grasped_object_cancels_but_does_not_recover():
    def body(clock):
        node = make_node(clock)
        node.object_grasped = True
        handle = start_motion(node)
        node.abort_sequence('prueba')
        assert handle.cancel_requests == 1          # el brazo se detiene
        assert node.faulted and node.abort_pending is None
        assert node.arm_action_client.sent == []    # pero no se mueve a ciegas
    run_with_clock(body)


def test_nothing_active_recovers_immediately():
    def body(clock):
        node = make_node(clock)
        start_motion(node, status='idle')
        node.arm_goal_handle = None
        node.abort_sequence('prueba')
        assert node.abort_pending is None
        assert len(node.arm_action_client.sent) == 1
        assert node.sequence_kind == 'recovery_home'
    run_with_clock(body)


def test_goal_not_yet_accepted_waits_settle_time():
    def body(clock):
        node = make_node(clock)
        start_motion(node, status='waiting')       # sin handle todavia
        node.abort_sequence('prueba')
        assert node.abort_pending is not None
        node.control_loop()
        assert node.arm_action_client.sent == []
        clock.now += node.abort_settle_time + 0.01
        node.control_loop()
        assert len(node.arm_action_client.sent) == 1
    run_with_clock(body)


def test_late_accepted_stale_goal_is_cancelled():
    def body(clock):
        node = make_node(clock)
        handle = FakeHandle()
        handle.accepted = True
        node.arm_goal_id = 5
        stale = FakeFuture(handle)
        node.arm_goal_response_callback(stale, 4)   # id viejo
        assert handle.cancel_requests == 1
    run_with_clock(body)


def test_waits_for_action_server_before_initializing():
    def body(clock):
        node = make_node(clock, ready=False)
        node.initialized = False
        node.state = 'HOME'
        node.current_positions = dict(zip(JOINTS, [0.0] * 4))
        node.control_loop()
        assert not node.initialized and node.state == 'HOME'
        node.arm_action_client.ready = True
        node.control_loop()
        assert node.initialized and node.state == 'DETECTAR'
    run_with_clock(body)
