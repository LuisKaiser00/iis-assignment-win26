#!/usr/bin/env python3
import os
import time
import subprocess
import math
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

os.environ.setdefault("DISPLAY", ":1")
os.environ.setdefault("MUJOCO_GL", "glfw")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.adapters.multi_sim import (
    MujocoSim,
    MujocoActuator,
    MujocoCamera,
    FixedConnection,
    HomogeneousTransformationMatrix,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    PositionServo,
    VelocityServo,
)
from semantic_digital_twin.world_description.connection_properties import (
    ServoGains,
    VelocityServoGains,
)
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.camera_model import (
    FieldOfViewCameraModel,
    CameraResolution,
    CameraRange,
    CameraModality,
    FieldOfView,
)
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.world_description.geometry import Scale, Box, Cylinder, Color

try:
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
except ImportError:
    from semantic_digital_twin.world_description.world_entity import ShapeCollection


def add_parametrized_actuators(world, params: dict) -> None:
    """Create PositionServo / VelocityServo actuators with MujocoActuator specs."""
    dof_by_name = {dof.name.name: dof for dof in world.degrees_of_freedom}
    prefix = world.name or "domestic_serving_system"

    for joint_name, cfg in params.items():
        dof = dof_by_name.get(joint_name)
        if dof is None:
            raise ValueError(f"DOF not found: {joint_name}")

        if cfg["kind"] == "velocity":
            gains = VelocityServoGains(
                damping=cfg["damping"],
                torque_limit=cfg["torque_limit"],
            )
            servo = VelocityServo(
                name=PrefixedName(name=f"{joint_name}_vel_servo", prefix=prefix),
                gains=gains,
            )
            servo.add_dof(dof)
            mj_act = MujocoActuator.create_velocity_servo(servo)
        elif cfg["kind"] == "position":
            gains = ServoGains(
                stiffness=cfg["stiffness"],
                damping=cfg["damping"],
                torque_limit=cfg["torque_limit"],
            )
            servo = PositionServo(
                name=PrefixedName(name=f"{joint_name}_pos_servo", prefix=prefix),
                gains=gains,
            )
            servo.add_dof(dof)
            mj_act = MujocoActuator.create_servo(servo)
        else:
            raise ValueError(f"Unsupported actuator kind: {cfg['kind']}")

        servo.simulator_additional_properties.append(mj_act)
        world.add_actuator(servo)



def attach_rgbd_camera_to_link(
    world,
    link_name: str = "camera_link",
    width: int = 640,
    height: int = 480,
    fovy: float = 58.0,
    min_dist: float = 0.1,
    max_dist: float = 5.0,
):
    """Attach an RGB-D camera on an existing robot link frame."""
    cam_body = world.get_body_by_name(link_name)
    if cam_body is None:
        raise ValueError(f"Body '{link_name}' not found in world.")

    prefix = world.name or "domestic_serving_system"
    mj_cam = MujocoCamera(
        name=f"{link_name}_rgbd",
        body=cam_body,
        fovy=fovy,
        resolution=[float(width), float(height)],
    )
    if mj_cam not in cam_body.simulator_additional_properties:
        cam_body.simulator_additional_properties.append(mj_cam)

    fov_rad = float(fovy) * 3.141592653589793 / 180.0
    fov = FieldOfView(vertical_angle=fov_rad, horizontal_angle=2 * math.atan((width / height) * math.tan(fov_rad / 2)))
    cam_model = FieldOfViewCameraModel(
        angular_extent=fov,
        image_resolution=CameraResolution(width=width, height=height),
    )
    modalities = (CameraModality.COLOR, CameraModality.DEPTH)
    cam_sensor = Camera(
        name=PrefixedName(name=f"{link_name}_rgbd_camera", prefix=prefix),
        root=cam_body,
        camera_model=cam_model,
        camera_range=CameraRange(
            minimum_distance=min_dist,
            maximum_distance=max_dist,
        ),
        modalities=modalities,
        simulator_additional_properties=[mj_cam],
    )
    if hasattr(world, "add_sensor"):
        world.add_sensor(cam_sensor)
    return cam_sensor



def render_and_save_rgbd(
    multi_sim,
    camera_name: str = "camera_link_rgbd",
    width: int = 640,
    height: int = 480,
    rgb_path: str = "rgbd_rgb.png",
    depth_path: str = "rgbd_depth.png",
    combined_path: str = "rgbd_panel.png",
):
    """Render RGB and depth images from the specified camera and save to disk."""
    model = multi_sim.simulator._mj_model
    data = multi_sim.simulator._mj_data

    cam_id = find_named(model, "camera", camera_name)

    max_w = int(model.vis.global_.offwidth)
    max_h = int(model.vis.global_.offheight)
    render_w = min(width, max_w) if max_w > 0 else width
    render_h = min(height, max_h) if max_h > 0 else height

    renderer = mujoco.Renderer(model, height=render_h, width=render_w)
    try:
        renderer.update_scene(data, camera=cam_id)
        rgb = renderer.render().copy()

        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam_id)
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
    finally:
        renderer.close()

    plt.imsave(rgb_path, rgb)
    np.save(Path(depth_path).with_suffix(".npy"), depth)

    fig_d, ax_d = plt.subplots(figsize=(6, 4.5))
    im_d = ax_d.imshow(depth, cmap="plasma")
    ax_d.set_title(f"Depth [m] ({camera_name})")
    ax_d.axis("off")
    fig_d.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04)
    fig_d.tight_layout()
    fig_d.savefig(depth_path, dpi=150)
    plt.close(fig_d)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].imshow(rgb)
    axes[0].set_title(f"RGB ({camera_name})")
    axes[0].axis("off")

    im_depth = axes[1].imshow(depth, cmap="plasma")
    axes[1].set_title(f"Depth [m] ({camera_name})")
    axes[1].axis("off")
    fig.colorbar(im_depth, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(combined_path, dpi=150)
    plt.close(fig)

    print(f"Saved {rgb_path}, {depth_path}, and {combined_path}")
    return rgb, depth




# Model-specific configuration derived from the uploaded Assignment 2 model.
from model_config import (HERE, TABLE_TOP, TABLE_CENTER, TABLE_SIZE, MILK_SIZE,
    CUP_HEIGHT, BASE_POSITION, MILK_POS, CUP_POS, STOW, ARM_JOINTS,
    FINGER_JOINTS, WHEEL_JOINTS, ACTUATOR_PARAMS, targets, convert_xacro, validate_model)


def inspect_urdf(urdf_path):
    robot = ET.parse(urdf_path).getroot()
    print("Links:", [link.get("name") for link in robot.findall("link")])
    print("Joints:", [(j.get("name"), j.get("type")) for j in robot.findall("joint")])
    return robot


def actuator_parameters(robot, world):
    available = {dof.name.name for dof in world.degrees_of_freedom}
    print("SDT DOFs:", sorted(available))
    missing = set(ACTUATOR_PARAMS) - available
    if missing:
        raise ValueError(f"Missing SDT DOFs: {sorted(missing)}")
    return ACTUATOR_PARAMS


def make_body(name, shape):
    return Body(name=PrefixedName(name=name, prefix="env"),
                visual=ShapeCollection([shape]), collision=ShapeCollection([shape]))


def add_fixed_box(world, name, size, center, color):
    shape = Box(scale=Scale(*size), color=Color.from_rgba(*color))
    body = make_body(name, shape)
    world.add_connection(FixedConnection(
        parent=world.root, child=body,
        parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
            x=center[0], y=center[1], z=center[2])))
    return body


def add_free_body(world, name, shape):
    body = make_body(name, shape)
    conn = Connection6DoF.create_with_dofs(parent=world.root, child=body, world=world)
    world.add_connection(conn)
    return conn


def set_position(world, connection, xyz):
    for dof, value in zip((connection.x, connection.y, connection.z), xyz):
        world.state[dof.id].position = value


def build_world(urdf_path=HERE / "new_root.urdf"):
    robot = inspect_urdf(urdf_path)
    world = URDFParser(Path(urdf_path).read_text()).create_world()
    base = world.get_body_by_name("base_link")
    camera = world.get_body_by_name("camera_link")
    if base is None or camera is None:
        raise ValueError("The revised URDF must contain base_link and camera_link")
    root_conn = world.get_connection(world.root, base)
    params = actuator_parameters(robot, world)
    x, y = TABLE_CENTER
    with world.modify_world():
        if root_conn is not None:
            world.remove_connection(root_conn)
        c_robot = Connection6DoF.create_with_dofs(parent=world.root, child=base, world=world)
        world.add_connection(c_robot)
        # Kitchen furniture is fixed; robot, milk and cup are dynamic objects.
        add_fixed_box(world, "floor", (6.5, 6.5, 0.02), (0., 0., -0.01), (0.78, 0.77, 0.71, 1.))
        sx, sy, sz = TABLE_SIZE
        add_fixed_box(world, "table_top", TABLE_SIZE, (x, y, TABLE_TOP - sz/2), (0.58, 0.39, 0.23, 1.))
        leg_h = TABLE_TOP - sz
        for i, dx in enumerate((-sx/2 + 0.05, sx/2 - 0.05)):
            for j, dy in enumerate((-sy/2 + 0.05, sy/2 - 0.05)):
                add_fixed_box(world, f"table_leg_{i}_{j}", (0.06, 0.06, leg_h),
                              (x+dx, y+dy, leg_h/2), (0.48, 0.32, 0.20, 1.))
        # A separate counter and two cupboards establish the kitchen context.
        add_fixed_box(world, "kitchen_lower_cabinets", (0.58, 1.6, 0.86), (1.90, 0., 0.43), (0.82, 0.82, 0.78, 1.))
        add_fixed_box(world, "kitchen_countertop", (0.64, 1.64, 0.04), (1.90, 0., 0.88), (0.37, 0.39, 0.41, 1.))
        for i, cy in enumerate((-0.41, 0.41)):
            add_fixed_box(world, f"upper_cabinet_{i}", (0.35, 0.78, 0.50), (2.02, cy, 1.65), (0.82, 0.82, 0.78, 1.))
        add_fixed_box(world, "kitchen_back_wall", (0.05, 2.8, 2.4), (2.25, 0., 1.2), (0.89, 0.88, 0.84, 1.))
        milk_shape = Box(scale=Scale(*MILK_SIZE), color=Color.from_rgba(0.9, 0.15, 0.1, 1.))
        cup_shape = Cylinder(width=0.08, height=CUP_HEIGHT, color=Color.from_rgba(0.05, 0.25, 0.9, 1.))
        c_milk = add_free_body(world, "milk_box", milk_shape)
        c_cup = add_free_body(world, "blue_cup", cup_shape)
        add_parametrized_actuators(world, params)
        # camera_link already uses the MuJoCo convention, via the URDF joint.
        attach_rgbd_camera_to_link(world, link_name="camera_link")
    set_position(world, c_robot, BASE_POSITION)
    set_position(world, c_milk, MILK_POS)
    set_position(world, c_cup, CUP_POS)
    dofs = {d.name.name: d for d in world.degrees_of_freedom}
    for name, angle in zip(ARM_JOINTS, STOW):
        world.state[dofs[name].id].position = float(angle)
    for name in FINGER_JOINTS:
        world.state[dofs[name].id].position = 0.0
    print("Initial positions:", {"milk": MILK_POS, "cup": CUP_POS, "base": BASE_POSITION})
    return world, "camera_link_rgbd"


def find_named(model, kind, name):
    count = {"body": model.nbody, "camera": model.ncam, "joint": model.njnt}[kind]
    names = [(i, getattr(model, kind)(i).name) for i in range(count)]
    hits = [i for i, n in names if n == name or (n and n.endswith(name))]
    if len(hits) != 1:
        raise ValueError(f"Cannot uniquely find {kind} {name}: {names}")
    return hits[0]


def current_base(sim):
    model, data = sim.simulator._mj_model, sim.simulator._mj_data
    i = find_named(model, "body", "base_link")
    return data.xpos[i].copy()


def print_targets(sim):
    base = current_base(sim)
    print("Current base (x,y,z):", base)
    if abs(base[1]) > .02:
        print("Align the base with the carton at y=0 before using planar IK.")
    for phase, q in targets(base_x=float(base[0]), base_z=float(base[2])).items():
        print(phase, dict(zip(ARM_JOINTS, np.round(q, 4))))


def set_targets(sim, values):
    """Optional direct control if GUI sliders do not overwrite ctrl.
    GUI control remains the intended procedure for this exercise.
    """
    model, data = sim.simulator._mj_model, sim.simulator._mj_data
    for name, value in values.items():
        jid = find_named(model, "joint", name)
        ids = [i for i in range(model.nu) if model.actuator_trnid[i, 0] == jid
               and int(model.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT)]
        if len(ids) != 1:
            raise ValueError(f"No unique joint actuator for {name}: {ids}")
        data.ctrl[ids[0]] = float(value)


def start_simulation(world):
    sim = MujocoSim(world=world, headless=False)
    sim.start_simulation()
    model = sim.simulator._mj_model
    print("MuJoCo cameras:", [model.camera(i).name for i in range(model.ncam)])
    print("MuJoCo actuators:", [model.actuator(i).name for i in range(model.nu)])
    set_targets(sim, {**dict(zip(ARM_JOINTS, STOW)), **dict.fromkeys(WHEEL_JOINTS, 0.), **dict.fromkeys(FINGER_JOINTS, 0.)})
    return sim


def capture_phase(sim, camera_name, phase):
    """Save real simulator observations, never synthetic placeholders."""
    if phase not in ("approach", "grasp", "lift"):
        raise ValueError("Unknown phase")
    model, data = sim.simulator._mj_model, sim.simulator._mj_data
    milk_id = find_named(model, "body", "milk_box")
    left_id = find_named(model, "body", "left_finger")
    right_id = find_named(model, "body", "right_finger")
    contacts = set()
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 < 0 or contact.geom2 < 0:
            continue
        pair = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
        if milk_id in pair:
            contacts.update(pair - {milk_id})
    pos = data.xpos[milk_id].copy()
    # Use the actual orientation to calculate the lowest point of the box.
    rotation = data.xmat[milk_id].reshape(3, 3)
    bottom = float(pos[2] - np.abs(rotation[2]) @ (np.array(MILK_SIZE)/2))
    record = {"phase": phase, "sim_time_s": float(data.time), "carton_center_m": pos.tolist(),
              "carton_bottom_m": bottom, "left_finger_contact": left_id in contacts,
              "right_finger_contact": right_id in contacts, "base_position_m": current_base(sim).tolist()}
    if phase == "grasp" and not (left_id in contacts and right_id in contacts):
        print("WARNING: both finger contacts were not detected; inspect the grasp before submission.")
    if phase == "lift" and bottom <= TABLE_TOP + .03:
        raise RuntimeError(f"Carton is not lifted above the table (bottom={bottom:.3f} m).")
    if phase == "lift" and not (left_id in contacts and right_id in contacts):
        print("WARNING: lift has no verified two-finger contact at this instant.")
    folder = HERE / "media"
    folder.mkdir(exist_ok=True)
    images = render_and_save_rgbd(sim, camera_name=camera_name,
        rgb_path=str(folder / f"{phase}_rgb.png"),
        depth_path=str(folder / f"{phase}_depth.png"),
        combined_path=str(folder / f"{phase}_panel.png"))
    (folder / f"{phase}_state.json").write_text(json.dumps(record, indent=2))
    print(record)
    return images
