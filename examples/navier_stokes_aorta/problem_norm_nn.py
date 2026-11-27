import torch
import numpy as np
from functools import partial

from multipinn.condition import *
from multipinn.geometry import *
from examples.navier_stokes_aorta.utils import *
from multipinn.geometry.geometry import Geometry
from multipinn import *
from examples.navier_stokes_aorta.inlet_profile import ContinuousInletProfile, continuous_inlet_target
from examples.navier_stokes_aorta.efficient_derivatives import forward_residual


class Area(Geometry):
    def __init__(self, points, values = None):
        self.points = points
        self.values = values

        bot = torch.min(self.points, dim=0).values.cpu().numpy()
        top = torch.max(self.points, dim=0).values.cpu().numpy()
        super().__init__(self.points.shape[1], (bot, top), np.linalg.norm(top - bot))

    def random_points(self, n, random="pseudo"):
        indices = torch.randperm(self.points.shape[0], device=self.points.device)[:n]
        sample_points = self.points[indices].requires_grad_()
        sample_points.vals = self.values[indices] if self.values is not None else None
        return sample_points
    

class BalancedTimeArea(Area):
    """Equal sample counts per reserved time; n is a total generator budget."""

    def __init__(self, points, values):
        super().__init__(points, values)
        self.time_rows = [torch.where(points[:, 3] == t)[0] for t in points[:, 3].unique(sorted=True)]

    def random_points(self, n, random="pseudo"):
        count = min(n // len(self.time_rows), min(len(rows) for rows in self.time_rows))
        if count < 1:
            raise ValueError("fem_points must allow at least one point per known time")
        indices = torch.cat([
            rows[torch.randperm(len(rows), device=rows.device)[:count]] for rows in self.time_rows
        ])
        indices = indices[torch.randperm(len(indices), device=indices.device)]
        sample_points = self.points[indices].requires_grad_()
        sample_points.vals = self.values[indices]
        return sample_points


class AreaRandomTime(Geometry):
    def __init__(self, points, tmin, tmax, values = None, fixed_space=False):
        self.points = points
        self.values = values
        self.tmin = tmin
        self.tmax = tmax
        self.fixed_space = fixed_space
        self._spatial_indices = None

        bot = np.append(torch.min(self.points, dim=0).values.cpu().numpy(), tmin).astype(np.float32)
        top = np.append(torch.max(self.points, dim=0).values.cpu().numpy(), tmax).astype(np.float32)
        super().__init__(self.points.shape[1] + 1, (bot, top), np.linalg.norm(top - bot))

    def random_points(self, n, random="pseudo"):
        count = min(n, len(self.points))
        if not self.fixed_space or self._spatial_indices is None or len(self._spatial_indices) != count:
            self._spatial_indices = torch.randperm(len(self.points), device=self.points.device)[:count]
        indices = self._spatial_indices
        times = torch.empty(len(indices), 1, device=self.points.device).uniform_(self.tmin, self.tmax)
        sample_points = torch.hstack((self.points[indices], times)).requires_grad_()
        sample_points.vals = self.values[indices] if self.values is not None else None
        return sample_points

def get_points_and_normals(dir):
    data = read_vtp(dir)
    pts = extract_polydata_points(data)
    normals = extract_field_from_poly(data, "Normals")

    return (torch.from_numpy(r).float().cuda() for r in (pts, normals))


def reverse_residual(model, arg, *args, point_scaler, val_scaler, momentum_scale=1, continuit_scale=1,
                     viscosity=0.0035 / 1040, apply_scaling=True):
    f = model(arg)
    u_s, v_s, w_s, p_s = unpack(f)

    # Получаем std (стандартные отклонения) из скалеров
    Lx_std, Ly_std, Lz_std, Lt_std = point_scaler.std
    u_std, v_std, w_std, p_std = val_scaler.std

    # --- Chain Rule for 1st derivatives ---
    # d(scaled_output) / d(scaled_input)

    u_x_s, u_y_s, u_z_s, u_t_s = unpack(grad(u_s, arg))
    v_x_s, v_y_s, v_z_s, v_t_s = unpack(grad(v_s, arg))
    w_x_s, w_y_s, w_z_s, w_t_s = unpack(grad(w_s, arg))
    p_x_s, p_y_s, p_z_s, p_t_s = unpack(grad(p_s, arg))

    # d(u*)/d(x) = ( d(u_s)/d(x_s) ) * ( u_std / Lx_std )
    u_x = u_x_s * u_std / Lx_std
    v_x = v_x_s * v_std / Lx_std
    w_x = w_x_s * w_std / Lx_std
    p_x = p_x_s * p_std / Lx_std

    u_y = u_y_s * u_std / Ly_std
    v_y = v_y_s * v_std / Ly_std
    w_y = w_y_s * w_std / Ly_std
    p_y = p_y_s * p_std / Ly_std

    u_z = u_z_s * u_std / Lz_std
    v_z = v_z_s * v_std / Lz_std
    w_z = w_z_s * w_std / Lz_std
    p_z = p_z_s * p_std / Lz_std

    u_t = u_t_s * u_std / Lt_std
    v_t = v_t_s * v_std / Lt_std
    w_t = w_t_s * w_std / Lt_std

    # --- Chain Rule for 2nd derivatives ---
    u_xx_s, _, _, _ = unpack(grad(u_x_s, arg))
    v_xx_s, _, _, _ = unpack(grad(v_x_s, arg))
    w_xx_s, _, _, _ = unpack(grad(w_x_s, arg))

    _, u_yy_s, _, _ = unpack(grad(u_y_s, arg))
    _, v_yy_s, _, _ = unpack(grad(v_y_s, arg))
    _, w_yy_s, _, _ = unpack(grad(w_y_s, arg))

    _, _, u_zz_s, _ = unpack(grad(u_z_s, arg))
    _, _, v_zz_s, _ = unpack(grad(v_z_s, arg))
    _, _, w_zz_s, _ = unpack(grad(w_z_s, arg))

    # d^2(u*)/d(x^2) = ( d^2(u_s)/d(x_s^2) ) * ( u_std / Lx_std**2 )
    laplace_u = (u_xx_s * u_std / Lx_std**2) + (u_yy_s * u_std / Ly_std**2) + (u_zz_s * u_std / Lz_std**2)
    laplace_v = (v_xx_s * v_std / Lx_std**2) + (v_yy_s * v_std / Ly_std**2) + (v_zz_s * v_std / Lz_std**2)
    laplace_w = (w_xx_s * w_std / Lx_std**2) + (w_yy_s * w_std / Ly_std**2) + (w_zz_s * w_std / Lz_std**2)

    u, v, w, p = unpack(val_scaler.inverse_transform(f))

    # Navier-Stockes
    eq1 = (u_t + u * u_x + v * u_y + w * u_z) + p_x - viscosity * laplace_u
    eq2 = (v_t + u * v_x + v * v_y + w * v_z) + p_y - viscosity * laplace_v
    eq3 = (w_t + u * w_x + v * w_y + w * w_z) + p_z - viscosity * laplace_w
    eq4 = u_x + v_y + w_z

    if not apply_scaling:
        return [eq1, eq2, eq3, eq4]
    return [eq1 * momentum_scale, eq2 * momentum_scale, eq3 * momentum_scale, eq4 * continuit_scale]


def problem(mesh_data_dir, tmin, tmax, known_times,
            path_pnt_sc, path_val_sc,
            is_num_diff=True, noise_level=0.,
            momentum_scale=1, continuit_scale=1, inlet_scale=1, diff_step_1=1e-3, diff_step_2=3e-3,
            index_dir=None, inlet_profile_path=None, mass_n_points=3000, mass_n_times=4, derivative_backend=None):
    
    input_dim = 4
    output_dim = 4
    mu = 0.0035
    rho = 1040
    if derivative_backend not in (None, "forward_laplacian"):
        raise ValueError("problem.derivative_backend must be null or forward_laplacian")
    if mass_n_points < 1 or mass_n_times < 1:
        raise ValueError("Mass-conservation sampling budgets must be positive")

    point_scaler = Scaler(4).load(path_pnt_sc)
    val_scaler = Scaler(4).load(path_val_sc)

    inlet_profile = None
    if inlet_profile_path is not None:
        inlet_profile = ContinuousInletProfile(inlet_profile_path, dtype=point_scaler.mean.dtype).to(point_scaler.mean.device).eval()
        inlet_profile.validate_time_range(tmin, tmax)

    (
        wall_pts, outlet_pts, inner_pts, inlet_pts, inlet_vals, init_pts, init_vals
    ) = get_domain(mesh_data_dir, tmin, tmax, known_times=known_times, noise_level=noise_level, index_dir=index_dir, inlet_profile=inlet_profile)

    (
        (wall_pts, outlet_pts, inner_pts, inlet_pts, inlet_vals, init_pts, init_vals),
        tmin_s, tmax_s
    ) = scale_data(
        wall_pts, outlet_pts, inner_pts, inlet_pts, inlet_vals, init_pts, init_vals,
        tmin, tmax,
        point_scaler, val_scaler
    )
    outlet_normals = None

    inlet_sampler = BoundarySampler(mesh_data_dir + "/inlet/inlet_mesh.vtp", torch.device("cuda"))
    outlet1_sampler = BoundarySampler(mesh_data_dir + "/outlet/outlet1_mesh.vtp", torch.device("cuda"))
    outlet2_sampler = BoundarySampler(mesh_data_dir + "/outlet/outlet2_mesh.vtp", torch.device("cuda"))

    slice1_sampler = BoundarySampler(mesh_data_dir + "/slices/slice1_mesh.vtp", torch.device("cuda"))
    slice2_sampler = BoundarySampler(mesh_data_dir + "/slices/slice2_mesh.vtp", torch.device("cuda"))
    slice3_sampler = BoundarySampler(mesh_data_dir + "/slices/slice3_mesh.vtp", torch.device("cuda"))
    slice4_sampler = BoundarySampler(mesh_data_dir + "/slices/slice4_mesh.vtp", torch.device("cuda"))

    zero_raw_vec = torch.zeros(1, 4).cuda().float()
    zero_scaled_vec = val_scaler.transform(zero_raw_vec).flatten()
    u_zero_scaled = zero_scaled_vec[0]
    v_zero_scaled = zero_scaled_vec[1]
    w_zero_scaled = zero_scaled_vec[2]
    p_zero_scaled = zero_scaled_vec[3]

    def basic_symbols(model, arg):
        f = model(arg)
        u, v, w, p = unpack(f)
        x, y, z, t = unpack(arg)
        return f, u, v, w, p, x, y, z, t

    def inner_num(model, arg, *args, apply_scaling=True):
        f, u_s, v_s, w_s, p_s, x_s, y_s, z_s, t_s = basic_symbols(model, arg)

        # Получаем std (стандартные отклонения) из скалеров
        Lx_std, Ly_std, Lz_std, Lt_std = point_scaler.std
        u_std, v_std, w_std, p_std = val_scaler.std
        
        # --- Chain Rule for 1st derivatives ---
        # d(scaled_output) / d(scaled_input)
        # u_x_s, v_x_s, w_x_s, p_x_s = unpack(num_diff_random(model, arg, f, torch.tensor([[1, 0, 0, 0]]), max_eps=1e-2, min_eps=5e-3))
        # u_y_s, v_y_s, w_y_s, p_y_s = unpack(num_diff_random(model, arg, f, torch.tensor([[0, 1, 0, 0]]), max_eps=1e-2, min_eps=5e-3))
        # u_z_s, v_z_s, w_z_s, p_z_s = unpack(num_diff_random(model, arg, f, torch.tensor([[0, 0, 1, 0]]), max_eps=1e-2, min_eps=5e-3))
        # u_t_s, v_t_s, w_t_s, p_t_s = unpack(num_diff_random(model, arg, f, torch.tensor([[0, 0, 0, 1]]), max_eps=1e-2, min_eps=5e-3))

        u_x_s, v_x_s, w_x_s, p_x_s = unpack(num_diff(model, arg, f, torch.tensor([[1, 0, 0, 0]]), diff_step_1))
        u_y_s, v_y_s, w_y_s, p_y_s = unpack(num_diff(model, arg, f, torch.tensor([[0, 1, 0, 0]]), diff_step_1))
        u_z_s, v_z_s, w_z_s, p_z_s = unpack(num_diff(model, arg, f, torch.tensor([[0, 0, 1, 0]]), diff_step_1))
        u_t_s, v_t_s, w_t_s, p_t_s = unpack(num_diff(model, arg, f, torch.tensor([[0, 0, 0, 1]]), diff_step_1))


        # d(u*)/d(x) = ( d(u_s)/d(x_s) ) * ( u_std / Lx_std )
        u_x = u_x_s * u_std / Lx_std
        v_x = v_x_s * v_std / Lx_std
        w_x = w_x_s * w_std / Lx_std
        p_x = p_x_s * p_std / Lx_std
        
        u_y = u_y_s * u_std / Ly_std
        v_y = v_y_s * v_std / Ly_std
        w_y = w_y_s * w_std / Ly_std
        p_y = p_y_s * p_std / Ly_std
        
        u_z = u_z_s * u_std / Lz_std
        v_z = v_z_s * v_std / Lz_std
        w_z = w_z_s * w_std / Lz_std
        p_z = p_z_s * p_std / Lz_std
        
        u_t = u_t_s * u_std / Lt_std
        v_t = v_t_s * v_std / Lt_std
        w_t = w_t_s * w_std / Lt_std

        # --- Chain Rule for 2nd derivatives ---
        u_xx_s, v_xx_s, w_xx_s, _ = unpack(num_diff_second_same(model, arg, f, torch.tensor([[1, 0, 0, 0]]), eps=diff_step_2))
        u_yy_s, v_yy_s, w_yy_s, _ = unpack(num_diff_second_same(model, arg, f, torch.tensor([[0, 1, 0, 0]]), eps=diff_step_2))
        u_zz_s, v_zz_s, w_zz_s, _ = unpack(num_diff_second_same(model, arg, f, torch.tensor([[0, 0, 1, 0]]), eps=diff_step_2))

        # d^2(u*)/d(x^2) = ( d^2(u_s)/d(x_s^2) ) * ( u_std / Lx_std**2 )
        laplace_u = (u_xx_s * u_std / Lx_std**2) + (u_yy_s * u_std / Ly_std**2) + (u_zz_s * u_std / Lz_std**2)
        laplace_v = (v_xx_s * v_std / Lx_std**2) + (v_yy_s * v_std / Ly_std**2) + (v_zz_s * v_std / Lz_std**2)
        laplace_w = (w_xx_s * w_std / Lx_std**2) + (w_yy_s * w_std / Ly_std**2) + (w_zz_s * w_std / Lz_std**2)

        u, v, w, p = unpack(val_scaler.inverse_transform(f))

        # Navier-Stockes
        eq1 = (u_t + u * u_x + v * u_y + w * u_z) + p_x - mu / rho * laplace_u
        eq2 = (v_t + u * v_x + v * v_y + w * v_z) + p_y - mu / rho * laplace_v
        eq3 = (w_t + u * w_x + v * w_y + w * w_z) + p_z - mu / rho * laplace_w
        eq4 = u_x + v_y + w_z

        # return [eq1, eq2, eq3, eq4]
        if not apply_scaling:
            return [eq1, eq2, eq3, eq4]
        return [eq1 * momentum_scale, eq2 * momentum_scale, eq3 * momentum_scale, eq4 * continuit_scale]

    def walls(model, arg, *args):
        f, u_s, v_s, w_s, p_s, x, y, z, t = basic_symbols(model, arg)
        return [u_s - u_zero_scaled, v_s - v_zero_scaled, w_s - w_zero_scaled]
    
    def outlet(model, arg, *args):
        f, u_s, v_s, w_s, p_s, x, y, z, t = basic_symbols(model, arg)
        return [p_s - p_zero_scaled]

    def inlet(model, arg):
        f, u_s, v_s, w_s, p_s, x, y, z, t = basic_symbols(model, arg)
        if inlet_profile is None:
            u0_s, v0_s, w0_s, _ = unpack(arg.vals)
        else:
            u0_s, v0_s, w0_s = unpack(continuous_inlet_target(inlet_profile, arg, point_scaler, val_scaler))
        return [(u_s - u0_s) * inlet_scale, (v_s - v0_s) * inlet_scale, (w_s - w0_s) * inlet_scale]

    def data(model, arg):
        f, u_s, v_s, w_s, p_s, x, y, z, t = basic_symbols(model, arg)
        u0_s, v0_s, w0_s, p0_s = unpack(arg.vals)
        return [u_s - u0_s, v_s - v0_s, w_s - w0_s, p_s - p0_s]
        # return [u_s - u0_s, v_s - v0_s, w_s - w0_s]

    def mass_conservation(model, arg, n_pts=mass_n_points, n_times=mass_n_times):

        t_col = torch.empty(n_times, device="cuda").uniform_(tmin_s, tmax_s).repeat_interleave(n_pts).unsqueeze(1)

        all_pts = []
        all_normals = []
        all_areas = []

        samplers = [
            inlet_sampler, outlet1_sampler, outlet2_sampler,
            slice1_sampler, slice2_sampler, slice3_sampler, slice4_sampler
        ]

        for sampler in samplers:
            pts, normals = sampler.sample(n_pts * n_times)
            pts = point_scaler.transform(pts)
            all_pts.append(torch.hstack((pts, t_col)))
            all_normals.append(normals)
            all_areas.append(sampler.total_area)

        all_preds = model(torch.cat(all_pts, dim=0))
        all_vels = val_scaler.inverse_transform(all_preds)[:, :3]
        all_vels = torch.chunk(all_vels, len(samplers), dim=0)

        q_values = []
        for i in range(len(samplers)):
            vels = all_vels[i]
            normals = all_normals[i]
            
            dot = torch.sum(vels * normals, dim=1)
            q = dot.view(n_times, n_pts).sum(dim=1) * (all_areas[i] / n_pts)
            q_values.append(q)

        q_in = q_values[0]
        q_out1 = q_values[1]
        q_out2 = q_values[2]
        q_slices = q_values[3:]

        res = [
            (q_in - (q_out1 + q_out2)) * 1e4,
            *[(q_in - q_s)  * 1e4 for q_s in q_slices],
        ]
        return res

    print("inlet_pts:", inlet_pts.shape[0])
    print("wall_pts:", wall_pts.shape[0])
    print("outlet_pts:", outlet_pts.shape[0])
    print("init_pts:", init_pts.shape[0])
    print("inner_pts:", inner_pts.shape[0])
    inlet_geometry = (Area(inlet_pts, values=torch.hstack((inlet_vals, torch.full_like(inlet_vals[:, [0]], torch.nan))))
                      if inlet_profile is None else AreaRandomTime(inlet_pts[:, :3], tmin_s, tmax_s))
    print("inlet mode:", "discrete" if inlet_profile is None else f"continuous ({inlet_profile_path})")
    residual = inner_num
    if derivative_backend is not None or not is_num_diff:
        exact = forward_residual if derivative_backend == "forward_laplacian" else reverse_residual
        def inner(model, arg, *args, apply_scaling=True):
            return exact(model, arg, *args, point_scaler=point_scaler, val_scaler=val_scaler,
                         viscosity=mu / rho, momentum_scale=momentum_scale, continuit_scale=continuit_scale,
                         apply_scaling=apply_scaling)

        residual = inner
    pde = [
        Condition(inlet, inlet_geometry), # 0: Inlet data / analytic velocity at random times
        Condition(walls,   AreaRandomTime(wall_pts, tmin_s, tmax_s)), # 1: Wall (u*=0)
        Condition(outlet,    AreaRandomTime(outlet_pts, tmin_s, tmax_s, values=outlet_normals)), # 2: Outlet (p*=0)
        Condition(data, BalancedTimeArea(init_pts, values=init_vals)), # 3: Initial/data
        Condition(mass_conservation, AreaRandomTime(outlet_pts, tmin_s, tmax_s)), # 4: mass
        Condition(residual, AreaRandomTime(inner_pts, tmin_s, tmax_s, fixed_space=True)), # 5: PDE
    ]

    # Diagnostics can bypass residual scaling without changing training equations.
    pde[-1].diagnostic_function = partial(pde[-1].function, apply_scaling=False)
    pde[4].gradient_diagnostic_function = partial(mass_conservation, n_pts=256, n_times=4)
    
    return pde, input_dim, output_dim
