import math
import numpy as np

# Parameters from the tutorial
L1, L2, Lg = 0.45, 0.40, 0.12
m1, m2, mg = 3.0, 2.0, 0.5
m_base, m_milk = 25.0, 1.06
rw, g = 0.10, 9.81
sx, sy = 0.15, 0.45


def forward_kinematics(x_base, q):
    q1, q2, q3 = q
    q12 = q1 + q2
    phi = q12 + q3
    x = x_base + sx + L1*math.cos(q1) + L2*math.cos(q12) + Lg*math.cos(phi)
    y = sy + L1*math.sin(q1) + L2*math.sin(q12) + Lg*math.sin(phi)
    return np.array([x, y, phi])


def inverse_kinematics(x_base, target):
    x, y, phi = target
    dx = x - Lg*math.cos(phi) - (x_base + sx)
    dy = y - Lg*math.sin(phi) - sy
    c2 = (dx**2 + dy**2 - L1**2 - L2**2)/(2*L1*L2)
    if c2 < -1-1e-12 or c2 > 1+1e-12:
        raise ValueError('Target is outside the wrist workspace')
    q2 = -math.acos(np.clip(c2, -1, 1))  # elbow-up branch
    q1 = math.atan2(dy, dx) - math.atan2(L2*math.sin(q2), L1 + L2*math.cos(q2))
    q3 = phi - q1 - q2
    return np.array([q1, q2, q3])


def jacobian(q):
    q1, q2, q3 = q
    q12 = q1 + q2
    phi = q12 + q3
    s1, s12, sg = L1*math.sin(q1), L2*math.sin(q12), Lg*math.sin(phi)
    c1, c12, cg = L1*math.cos(q1), L2*math.cos(q12), Lg*math.cos(phi)
    return np.array([
        [-s1-s12-sg, -s12-sg, -sg],
        [c1+c12+cg, c12+cg, cg],
        [1.0, 1.0, 1.0]
    ])


def part2():
    target = np.array([1.48, 0.82, 0.0])
    wrist = target[:2] - np.array([Lg, 0.0])
    r_initial = np.linalg.norm(wrist - [0.30+sx, sy])
    r_moved = np.linalg.norm(wrist - [0.55+sx, sy])
    print('E6: Initial wrist distance = {:.6f} m (max. {:.2f} m)'.format(r_initial, L1+L2))
    print('    Reachable initially:', r_initial <= L1+L2)
    print('    Wrist distance after base motion = {:.6f} m'.format(r_moved))
    q = inverse_kinematics(0.55, target)
    print('    q [rad] =', q)
    print('    q [deg] =', np.degrees(q))
    print('    FK check [m, m, rad] =', forward_kinematics(0.55, q))
    assert np.allclose(forward_kinematics(0.55, q), target)
    J = jacobian(q)
    x_dot = np.array([0.15, 0.0, 0.0])
    q_dot = np.linalg.solve(J, x_dot)
    print('\nE7: J =\n', J)
    print('    det(J) = {:.6f}'.format(np.linalg.det(J)))
    print('    q_dot [rad/s] =', q_dot)
    print('    Velocity check =', J @ q_dot)
    assert np.allclose(J @ q_dot, x_dot)
    # Independent finite-difference check of the analytical Jacobian
    h = 1e-6
    J_num = np.column_stack([
        (forward_kinematics(0.55, q+h*e) - forward_kinematics(0.55, q-h*e))/(2*h)
        for e in np.eye(3)
    ])
    assert np.allclose(J, J_num, atol=1e-8)

    x_deep = 1.67
    x_base_initial = 0.30
    reach = L1+L2+Lg
    x_max_initial = x_base_initial+sx+reach
    x_base_singular = x_deep-sx-reach
    J_singular = jacobian(np.zeros(3))
    print('\nE8: Required reach = {:.6f} m (max. {:.2f} m)'.format(x_deep-(x_base_initial+sx), reach))
    print('    Maximum TCP x at initial base = {:.6f} m'.format(x_max_initial))
    print('    Base at workspace boundary = {:.6f} m'.format(x_base_singular))
    print('    J at boundary =\n', J_singular)
    print('    det(J) at boundary =', np.linalg.det(J_singular))
    q2 = math.radians(-45)
    wrist_reach = math.sqrt(L1**2+L2**2+2*L1*L2*math.cos(q2))
    x_base_bent = x_deep-sx-Lg-wrist_reach
    dx_base = x_base_bent-x_base_initial
    wheel_angle = dx_base/rw
    q_bent = inverse_kinematics(x_base_bent, [x_deep, sy, 0.0])
    print('    Base with elbow bend = {:.6f} m'.format(x_base_bent))
    print('    Total base translation = {:.6f} m'.format(dx_base))
    print('    Wheel rotation = {:.6f} rad = {:.6f} deg'.format(wheel_angle, math.degrees(wheel_angle)))
    print('    Extra motion from boundary = {:.6f} m'.format(x_base_bent-x_base_singular))
    print('    Bent q [deg] =', np.degrees(q_bent))
    print('    Bent det(J) = {:.6f}'.format(np.linalg.det(jacobian(q_bent))))
    assert np.allclose(forward_kinematics(x_base_singular, np.zeros(3)), [x_deep, sy, 0])
    assert np.linalg.matrix_rank(J_singular) == 2
    assert np.isclose(q_bent[1], q2)
    assert np.allclose(forward_kinematics(x_base_bent, q_bent), [x_deep, sy, 0])


def part3():
    m_total = m_base + m1 + m2 + mg
    F_wheel = m_total*0.8
    tau_wheel = F_wheel*rw
    print('E9: F_wheel = {:.6f} N, total wheel torque = {:.6f} Nm'.format(F_wheel, tau_wheel))
    tau_g = g*np.array([
        m1*L1 + m2*(L1+L2) + mg*(L1+L2+Lg),
        m2*L2 + mg*(L2+Lg),
        mg*Lg
    ])
    print('E10: Gravity-holding torques [Nm] =', tau_g)
    I22 = m2*L2**2 + mg*(L2+Lg)**2
    tau2 = I22*1.5 + tau_g[1]
    print('E11: I22 = {:.6f} kg m^2'.format(I22))
    print('     Inertial torque = {:.6f} Nm'.format(I22*1.5))
    print('     Total elbow torque = {:.6f} Nm'.format(tau2))


def part4():
    ay = 2.0
    mu_dry, mu_wet = 0.35, 0.18
    k_obj, d_max, w_m = 800.0, 0.030, 0.08
    lift_force = m_milk*(g+ay)
    F_min = lift_force/(2*mu_dry)
    F_max = k_obj*d_max
    d_min = F_min/k_obj
    w_min, w_max = w_m-2*d_max, w_m-2*d_min
    print('E12: Required upward friction = {:.6f} N'.format(lift_force))
    print('     Minimum force per finger = {:.6f} N'.format(F_min))
    print('E13: Admissible force per finger = [{:.6f}, {:.6f}] N'.format(F_min, F_max))
    print('     Indentation per side = [{:.6f}, {:.6f}] m'.format(d_min, d_max))
    print('     Finger gap = [{:.6f}, {:.6f}] m'.format(w_min, w_max))
    F_min_wet = lift_force/(2*mu_wet)
    print('E14: Wet minimum force per finger = {:.6f} N'.format(F_min_wet))
    print('     Required indentation = {:.6f} m'.format(F_min_wet/k_obj))
    print('     Safe wet lift possible:', F_min_wet <= F_max)
    q = inverse_kinematics(0.55, [1.48, 0.82, 0.0])
    f_ext = np.array([0.0, -m_milk*g, 0.0])
    delta_tau = -jacobian(q).T @ f_ext
    print('E15: External wrench [N, N, Nm] =', f_ext)
    print('     Additional holding torques [Nm] =', delta_tau)
    assert F_min <= F_max < F_min_wet
    # The payload torques can also be found from horizontal moment arms.
    lever_arms = np.array([1.48-(0.55+sx), L2*math.cos(q[0]+q[1])+Lg, Lg])
    assert np.allclose(delta_tau, m_milk*g*lever_arms)


if __name__ == '__main__':
    np.set_printoptions(precision=6, suppress=True)
    part2()
    print()
    part3()
    print()
    part4()
