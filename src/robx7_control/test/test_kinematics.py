import math

from robx7_control.kinematics import (
    ARM_JOINT_NAMES,
    Q2_LIMITS,
    Q3_LIMITS,
    Q4_LIMITS,
    forward_kinematics,
    inverse_kinematics,
    inverse_kinematics_oriented,
)


def test_home_matches_tf_tip_position():
    # Con todos los angulos en cero, las puntas quedan a z=1.255 m.
    # Coincide con el TF medido: gripper_base a 1.080 m y dedos de 0.175 m.
    x, y, z = forward_kinematics(0.0, 0.0, 0.0, 0.0)
    assert abs(x) < 1.0e-9
    assert abs(y) < 1.0e-9
    assert abs(z - 1.255) < 1.0e-9


def test_arm_joint_order():
    assert ARM_JOINT_NAMES == (
        "base_first_joint",
        "first_second_joint",
        "second_third_joint",
        "third_fourth_joint",
    )


def test_ik_fk_roundtrip_for_user_scene_points():
    # Puntos de prueba aproximados a la zona de objetos y destinos propuestos.
    points = (
        (0.4803, -0.2188, 0.610),
        (0.4803, 0.0000, 0.610),
        (0.4803, 0.2213, 0.610),
        (0.6500, -0.2200, 0.650),
        (0.6500, 0.0000, 0.650),
        (0.6500, 0.2200, 0.650),
    )
    for target in points:
        q = inverse_kinematics(*target)
        assert q is not None, target
        actual = forward_kinematics(*q)
        assert math.dist(actual, target) < 2.0e-4


def test_ik_respects_limits():
    q = inverse_kinematics(0.4803, -0.2188, 0.610)
    assert q is not None
    assert Q2_LIMITS[0] <= q[1] <= Q2_LIMITS[1]
    assert Q3_LIMITS[0] <= q[2] <= Q3_LIMITS[1]
    assert Q4_LIMITS[0] <= q[3] <= Q4_LIMITS[1]


def test_ik_uses_seed_for_continuity():
    target = (0.4803, 0.0, 0.610)
    first = inverse_kinematics(*target)
    assert first is not None
    second = inverse_kinematics(*target, seed=first)
    assert second is not None
    assert math.dist(first, second) < 1.0e-3


def test_ik_rejects_unreachable_destination():
    # El destino original x=1.0, y=0.22 queda fuera del alcance geometrico.
    assert inverse_kinematics(1.0, 0.22, 0.650) is None

def test_oriented_ik_reaches_all_three_cubes():
    targets = (
        (0.4803, -0.2188, 0.610),
        (0.4803, 0.0000, 0.610),
        (0.4803, 0.2213, 0.610),
    )

    tool_pitch = 2.1

    for target in targets:
        q = inverse_kinematics_oriented(
            *target,
            tool_pitch=tool_pitch,
        )

        assert q is not None, target

        actual = forward_kinematics(*q)
        assert math.dist(actual, target) < 2.0e-4

        assert abs(q[1] + q[2] + q[3] - tool_pitch) < 1.0e-6


def test_oriented_ik_respects_joint_limits():
    q = inverse_kinematics_oriented(
        0.4803, 0.0, 0.610, 2.1
    )

    assert q is not None
    assert Q2_LIMITS[0] <= q[1] <= Q2_LIMITS[1]
    assert Q3_LIMITS[0] <= q[2] <= Q3_LIMITS[1]
    assert Q4_LIMITS[0] <= q[3] <= Q4_LIMITS[1]


def test_oriented_ik_rejects_unreachable_pose():
    assert inverse_kinematics_oriented(
        0.4803, 0.0, 0.610, math.pi
    ) is None