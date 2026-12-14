"""Geometry and nominal kinematic targets for the revised Assignment 2 robot."""
from pathlib import Path
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
TABLE_TOP = 0.72
TABLE_CENTER = (0.90, 0.0)
TABLE_SIZE = (0.60, 0.80, 0.04)
MILK_SIZE = (0.07, 0.07, 0.195)
CUP_HEIGHT = 0.10
MILK_POS = (0.78, 0.0, TABLE_TOP + MILK_SIZE[2] / 2)
CUP_POS = (0.92, 0.25, TABLE_TOP + CUP_HEIGHT / 2)
BASE_POSITION = (-0.35, 0.0, 0.002)
FINAL_BASE_X = 0.0
L1, L2, TOOL = 0.48, 0.42, 0.215  # wrist to centre of finger pads
SHOULDER_Z = 0.72
STOW = np.array([-1.4, 2.4, -1.0])
ARM_JOINTS = ('shoulder_pitch', 'elbow_pitch', 'wrist_pitch')
FINGER_JOINTS = ('left_finger_slide', 'right_finger_slide')
WHEEL_JOINTS = tuple(f'{p}_{s}_wheel_joint' for p in ('front', 'rear') for s in ('left', 'right'))
ACTUATOR_PARAMS = {name: dict(kind='velocity', damping=4.0, torque_limit=10.0) for name in WHEEL_JOINTS}
for name, kp, kd, limit in zip(ARM_JOINTS, (650., 450., 180.), (40., 25., 10.), (55., 35., 12.)):
    ACTUATOR_PARAMS[name] = dict(kind='position', stiffness=kp, damping=kd, torque_limit=limit)
for name in FINGER_JOINTS:
    ACTUATOR_PARAMS[name] = dict(kind='position', stiffness=2500., damping=20., torque_limit=35.)


def convert_xacro(source=HERE/'root.xacro', target=HERE/'new_root.urdf'):
    source, target = Path(source).resolve(), Path(target).resolve()
    if shutil.which('xacro'):
        subprocess.run(['xacro', source.name, '-o', str(target)], cwd=source.parent, check=True)
    else:
        # Same standalone expander as in Assignment 2. No ROS required for this subset.
        from expand_xacro import expand
        ET.ElementTree(expand(source)).write(target, encoding='unicode', xml_declaration=True)
        print('ROS xacro not installed; used the Assignment 2 subset expander.')
    ET.parse(target)
    return target


def ik(x, z, base_x=FINAL_BASE_X, base_z=0.0):
    """Elbow-up IK; +pitch in URDF rotates +X towards -Z."""
    wx = x - base_x - TOOL
    wz = z - base_z - SHOULDER_Z
    c = (wx*wx + wz*wz - L1*L1 - L2*L2)/(2*L1*L2)
    if not -1.0 <= c <= 1.0:
        raise ValueError('Unreachable wrist target')
    q2 = math.acos(c)
    q1 = math.atan2(-wz, wx) - math.atan2(L2*math.sin(q2), L1+L2*math.cos(q2))
    return np.array([q1, q2, -q1-q2])


def fk(q, base_x=FINAL_BASE_X, base_z=0.0):
    angles = np.cumsum(q)
    lengths = np.array([L1, L2, TOOL])
    return np.array([base_x + lengths @ np.cos(angles), base_z + SHOULDER_Z - lengths @ np.sin(angles), angles[-1]])


def targets(base_x=FINAL_BASE_X, base_z=0.0):
    x, _, z = MILK_POS
    return {'approach': ik(x-0.13, z, base_x, base_z), 'grasp': ik(x, z, base_x, base_z),
            'lift': ik(x, z+0.15, base_x, base_z)}


def validate_model(path=HERE/'new_root.urdf'):
    robot = ET.parse(path).getroot()
    links = {e.attrib['name'] for e in robot.findall('link')}
    joints = {e.attrib['name']:e for e in robot.findall('joint')}
    children = [j.find('child').get('link') for j in joints.values()]
    assert len(set(children)) == len(children)
    assert links - set(children) == {'base_link'}
    for j in joints.values():
        assert j.find('parent').get('link') in links and j.find('child').get('link') in links
    assert 'camera_link' in links
    assert set(ACTUATOR_PARAMS) == {n for n,j in joints.items() if j.get('type') in ('revolute','continuous','prismatic')}
    for name,cfg in ACTUATOR_PARAMS.items():
        assert cfg['torque_limit'] <= float(joints[name].find('limit').get('effort'))
    assert math.isclose(MILK_POS[2]-MILK_SIZE[2]/2, TABLE_TOP)
    assert math.isclose(CUP_POS[2]-CUP_HEIGHT/2, TABLE_TOP)
    # Base footprint clears table, even when reaching from the final base pose.
    assert FINAL_BASE_X + 0.33 < TABLE_CENTER[0]-TABLE_SIZE[0]/2
    for phase,q in {'stow':STOW, **targets()}.items():
        for name,angle in zip(ARM_JOINTS,q):
            limit=joints[name].find('limit')
            assert float(limit.get('lower')) <= angle <= float(limit.get('upper'))
        print(phase, 'joint targets [rad]:', np.round(q,4), 'TCP [x,z,pitch]:', np.round(fk(q),4))
    expected = [(MILK_POS[0]-.13,MILK_POS[2],0), (MILK_POS[0],MILK_POS[2],0), (MILK_POS[0],MILK_POS[2]+.15,0)]
    for q,xyz in zip(targets().values(),expected):
        assert np.allclose(fk(q),xyz,atol=1e-9)
    assert 0.14-2*0.045 < MILK_SIZE[1] < 0.14  # gripper can close around carton
    # Camera -Z points forward/down; both objects are within nominal vertical and horizontal FOV.
    a=math.radians(35); yaw=math.radians(15)
    forward=np.array([math.cos(a)*math.cos(yaw),math.cos(a)*math.sin(yaw),-math.sin(a)])
    right=np.array([math.sin(yaw),-math.cos(yaw),0.]); up=np.cross(right,forward)
    for base_x in (BASE_POSITION[0],FINAL_BASE_X):
        camera=np.array([base_x+.02,-.24,1.30])
        for point in (MILK_POS,CUP_POS,(MILK_POS[0],0,MILK_POS[2]+.15)):
            v=np.array(point)-camera; d=v@forward
            assert d>0.1 and abs(v@up/d)<math.tan(math.radians(29))
            assert abs(v@right/d)<(640/480)*math.tan(math.radians(29))
    print('PASS: URDF tree, actuator names/limits, object support, nominal IK, camera frustum, gripper span.')
    print('These checks do not establish contact dynamics or successful lifting.')
    return robot

if __name__ == '__main__':
    validate_model(convert_xacro())
