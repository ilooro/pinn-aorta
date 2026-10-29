import torch

from multipinn.condition import *
from multipinn.geometry import *


def problem(known_points, known_values):
    input_dim = 4
    output_dim = 4
    Nu = 1e-6

    def basic_symbols(model, arg):
        u, v, w, p = unpack(model(arg))
        t, x, y, z = unpack(arg)
        return u, v, w, p, t, x, y, z

    def inner(model, arg):
        u, v, w, p, t, x, y, z = basic_symbols(model, arg)

        u_t, u_x, u_y, u_z = unpack(grad(u, arg))
        v_t, v_x, v_y, v_z = unpack(grad(v, arg))
        w_t, w_x, w_y, w_z = unpack(grad(w, arg))
        p_t, p_x, p_y, p_z = unpack(grad(p, arg))

        _, u_xx, _, _ = unpack(grad(u_x, arg))
        _, v_xx, _, _ = unpack(grad(v_x, arg))
        _, w_xx, _, _ = unpack(grad(w_x, arg))

        _, _, u_yy, _ = unpack(grad(u_y, arg))
        _, _, v_yy, _ = unpack(grad(v_y, arg))
        _, _, w_yy, _ = unpack(grad(w_y, arg))

        _, _, _, u_zz = unpack(grad(u_z, arg))
        _, _, _, v_zz = unpack(grad(v_z, arg))
        _, _, _, w_zz = unpack(grad(w_z, arg))

        laplace_u = u_xx + u_yy + u_zz
        laplace_v = v_xx + v_yy + v_zz
        laplace_w = w_xx + w_yy + w_zz

        eq1 = u * u_x + v * u_y + w * u_z + p_x - Nu * laplace_u + u_t
        eq2 = u * v_x + v * v_y + w * v_z + p_y - Nu * laplace_v + v_t
        eq3 = u * w_x + v * w_y + w * w_z + p_z - Nu * laplace_w + w_t
        eq4 = u_x + v_y + w_z

        return [eq1, eq2, eq3, eq4]

    def no_flow(model, arg):
        u, v, w, p, t, x, y, z = basic_symbols(model, arg)
        return [u, v, w]

    def expert(model, arg, values):
        u, v, w, p, t, x, y, z = basic_symbols(model, arg)
        u0, v0, w0 = unpack(values)
        return [u - u0, v - v0, w - w0]

    box_size = 0.1
    max_t = 0.29
    domain = Hypercube([0, 0, 0, 0], [max_t] + [box_size] * 3)
    wall_bottom = Hypercube([0, 0, 0, 0], [max_t] + [box_size, box_size, 0])
    wall_side = Hypercube([0, 0, 0, 0], [max_t] + [box_size, 0, box_size])

    pde = [
        Condition(inner, domain),
        Condition(no_flow, wall_bottom),
        Condition(no_flow, wall_side),
        ConditionStatic(expert, known_points, known_values),
    ]

    return pde, input_dim, output_dim
