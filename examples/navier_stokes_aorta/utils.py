import numpy as np
import torch
import os, glob
from pathlib import Path
import pyvista as pv

from examples.navier_stokes_aorta.polydata_utils import *
from examples.navier_stokes_aorta.dataset_indices import (
    frame_time, time_key, points_hash, load_index_splits, load_pde_points,
    validate_spatial_separation,
)


# =============================== Validation ===============================

def error_l2(true, pred):
    return np.linalg.norm(true - pred, ord=2) / true.shape[0]
def norm_error_l2(true, pred):
    return np.linalg.norm(true - pred, ord=2) / np.linalg.norm(true, ord=2)
def norm_error_l1(true, pred):
    return np.linalg.norm(true - pred, ord=1) / np.linalg.norm(true, ord=1)
def norm_error_lmax(true, pred):
    return np.linalg.norm(true - pred, ord=np.inf) / np.linalg.norm(true, ord=np.inf)

def get_error(model_path, init_pts, init_vals, norm_error=norm_error_l2, batch_size=2000):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = torch.load(model_path, weights_only=False, map_location=device)
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, init_pts.shape[0], batch_size):
            preds.append(model(init_pts[i : i + batch_size].to(device)).cpu())

    preds = torch.vstack(preds).cpu().numpy()
    error_u = norm_error(init_vals[:, 0].cpu().numpy(), preds[:, 0])
    error_v = norm_error(init_vals[:, 1].cpu().numpy(), preds[:, 1])
    error_w = norm_error(init_vals[:, 2].cpu().numpy(), preds[:, 2])
    error_p = norm_error(init_vals[:, 3].cpu().numpy(), preds[:, 3])

    return error_u, error_v, error_w, error_p

def predict(model_path, pts, batch_size=2000):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = torch.load(model_path, weights_only=False, map_location=device)
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, pts.shape[0], batch_size):
            fields = model(pts[i : i + batch_size].to(device))
            preds.append(fields)

    return torch.vstack(preds)


# =============================== Data ===============================

def _collect_vtp_data(paths, field_names, device, indices=None, metadata=None):
    if not paths:
        raise ValueError("No VTP frames matched the requested times")
    arrays = [[] for _ in range(len(field_names) + 1)]
    for path in paths:
        t = frame_time(path)
        data = read_vtp(str(path))
        pts = extract_polydata_points(data)
        if metadata is not None and points_hash(pts) != metadata["cfd_points_sha256"]:
            raise ValueError(f"CFD coordinates/order changed: {path}")
        rows = indices[time_key(t)].numpy() if indices is not None else slice(None)
        pts = pts[rows]
        arrays[0].append(np.column_stack((pts, np.full(len(pts), t))))
        for values, name in zip(arrays[1:], field_names):
            field = extract_field_from_poly(data, name)[rows]
            values.append(field.reshape(len(pts), -1))
    device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    return tuple(torch.from_numpy(np.vstack(values)).float().to(device) for values in arrays)


def known_frame_paths(pattern, known_times, eps):
    paths = sorted(glob.glob(str(pattern)), key=frame_time)
    selected = []
    if known_times is None or len(known_times) == 0:
        raise ValueError("known_times must contain at least one time")
    for t in known_times:
        matches = [path for path in paths if abs(frame_time(path) - float(t)) < eps]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one CFD frame for t={t}, found {len(matches)}")
        if matches[0] in selected:
            raise ValueError(f"Duplicate requested time: {t}")
        selected.append(matches[0])
    return sorted(selected, key=frame_time)


def get_vtp_data(dir, field_names, known_times, *, split="train", index_dir=None, device=None, eps=1e-4):
    """Load exactly the reserved rows at each known time, without random subsampling.

    Use split='test' for held-out metrics. Time intervals belong to get_inlet_data.
    """
    base_dir = Path(dir).parent.parent
    train, metadata, test = load_index_splits(base_dir, index_dir)
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    indices = train if split == "train" else test
    selected = known_frame_paths(dir, known_times, eps)
    for path in selected:
        if time_key(frame_time(path)) not in indices:
            raise ValueError(f"No {split} indices for {path}")
    return _collect_vtp_data(selected, field_names, device, indices, metadata)


def get_inlet_data(dir, tmin, tmax, *, device=None, eps=1e-4):
    """Load inlet velocities in an interval, independently of the interior splits."""
    if tmax < tmin:
        raise ValueError("tmax must be >= tmin")
    paths = [path for path in glob.glob(str(dir)) if tmin - eps <= frame_time(path) <= tmax + eps]
    return _collect_vtp_data(sorted(paths, key=frame_time), ("U",), device)

def print_stat(data: torch.Tensor, name=""):
    print(name)
    print("  mean", " ".join(f"{v:.2e}" for v in data.mean(0)))
    print("  min", " ".join(f"{v:.2e}" for v in data.min(0).values))
    print("  max", " ".join(f"{v:.2e}" for v in data.max(0).values))

def geometry_points(path):
    reader = pv.get_reader(path)
    reader.disable_all_point_arrays()
    reader.disable_all_cell_arrays()
    return np.asarray(reader.read().points)


def get_domain(base_dir, tmin, tmax, known_times, eps=1e-4, noise_level=0., *, index_dir=None, device=None, inlet_profile=None):
    train_indices, metadata, test_indices = load_index_splits(base_dir, index_dir)
    inner_pts = load_pde_points(base_dir, metadata)
    reference_path = known_frame_paths(Path(base_dir, "data_inner/field_*.vtp"), known_times, eps)[0]
    reference = np.asarray(geometry_points(reference_path), dtype=np.float32)
    if points_hash(reference) != metadata["cfd_points_sha256"]:
        raise ValueError(f"CFD coordinates/order changed: {reference_path}")
    validate_spatial_separation(reference, inner_pts, train_indices, test_indices, metadata["coordinate_tolerance_m"])

    wall_pts = geometry_points(Path(base_dir, "wall/aortaWall_pts.vtp"))
    outlet1_pts = geometry_points(Path(base_dir, "outlet/outlet1_sobol.vtp"))
    outlet2_pts = geometry_points(Path(base_dir, "outlet/outlet2_sobol.vtp"))
    outlet_pts = np.vstack((outlet1_pts, outlet2_pts))

    device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    wall_pts, outlet_pts, inner_pts = (torch.from_numpy(r).float().to(device) for r in (wall_pts, outlet_pts, inner_pts))

    mask = ((-0.02 > wall_pts[:, 2]) & (wall_pts[:, 2] > -0.056)) | (-0.094 > wall_pts[:, 2])
    add_walls = wall_pts[mask]
    add_walls = add_walls[torch.randperm(add_walls.shape[0])][:60_000]

    wall_pts = torch.vstack((wall_pts[torch.randperm(wall_pts.shape[0])][:60_000], add_walls))
    print("walls points:", wall_pts.shape)

    if inlet_profile is None:
        inlet_pts, u_inlet_values = get_inlet_data(os.path.join(base_dir, "inlet/U/inlet_*"), tmin, tmax, device=device, eps=eps)
    else:
        # Only spatial positions are needed; discrete velocity exports are not
        # used as targets in the continuous-boundary experiment.
        xyz = extract_polydata_points(read_vtp(os.path.join(base_dir, "inlet/inlet_sobol.vtp")))
        inlet_pts = torch.from_numpy(np.column_stack((xyz, np.full(len(xyz), tmin)))).float().to(device)
        with torch.no_grad():
            u_inlet_values = inlet_profile(inlet_pts)
    init_pts, u_init_values, p_init_values = get_vtp_data(
        os.path.join(base_dir, "data_inner/field_*"), ("U", "p"), known_times,
        index_dir=index_dir, device=device, eps=eps,
    )
    p_init_values = p_init_values.reshape(-1, 1)

    inlet_vals = u_inlet_values
    init_vals = torch.hstack((u_init_values, p_init_values))

    # Add noise
    if noise_level > 0 and (inlet_vals.shape[0] > 0 or init_vals.shape[0] > 0):
        raise NotImplementedError()

    return wall_pts, outlet_pts, inner_pts, inlet_pts, inlet_vals, init_pts, init_vals


# =============================== Scaler ===============================

class Scaler:
    def __init__(self, n_features, device: torch.device = torch.device("cuda")):
        self.device = device
        self.mean = torch.zeros(n_features).to(self.device).float()
        self.std = torch.ones(n_features).to(self.device).float()
        
    def fit(self, data: torch.Tensor):
        if data.shape[0] == 0:
            print("Warning: Scaler.fit() получил пустые данные. Используются mean=0, std=1.")
            return

        self.mean = data.mean(dim=0).to(self.device)
        self.std = data.std(dim=0).to(self.device) + 1e-8

        return self

    def transform(self, data: torch.Tensor) -> torch.Tensor:
        n_features_data = data.shape[1]
        
        mean_subset = self.mean[:n_features_data]
        std_subset = self.std[:n_features_data]

        return (data - mean_subset) / std_subset

    def inverse_transform(self, data: torch.Tensor) -> torch.Tensor:
        n_features_data = data.shape[1]
        
        mean_subset = self.mean[:n_features_data]
        std_subset = self.std[:n_features_data]
        
        return data * std_subset + mean_subset
    
    def save(self, path: str):
        state = {
            'mean': self.mean,
            'std': self.std
        }
        torch.save(state, path)

    def load(self, path):
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.mean = state['mean']
        self.std = state['std']

        return self

def fit_scaler_on_data(data_dir, tmin, tmax, path_pnt_sc, path_val_sc, known_times, eps=1e-4, noise_level=0., *, index_dir=None):
    (
        wall_pts, outlet_pts, inner_pts, inlet_pts, inlet_vals, init_pts, init_vals
    ) = get_domain(data_dir, tmin, tmax, known_times, eps=eps, noise_level=noise_level, index_dir=index_dir)
    device = init_pts.device

    all_pts = torch.vstack((
        inlet_pts, init_pts,
        torch.hstack((wall_pts, torch.full((wall_pts.shape[0], 1), tmin, device=device))),
        torch.hstack((wall_pts, torch.full((wall_pts.shape[0], 1), tmax, device=device))),
        torch.hstack((outlet_pts, torch.full((outlet_pts.shape[0], 1), tmin, device=device))),
        torch.hstack((outlet_pts, torch.full((outlet_pts.shape[0], 1), tmax, device=device)))
    ))
    Scaler(4, device=device).fit(all_pts).save(path_pnt_sc)
    inlet_vals_p = torch.hstack((inlet_vals, torch.full_like(inlet_vals[:, [0]], init_vals[:, 3].mean())))
    all_vals = torch.vstack((inlet_vals_p, init_vals))
    Scaler(4, device=device).fit(all_vals).save(path_val_sc)

def scale_data(wall_pts, outlet_pts, inner_pts, inlet_pts, inlet_vals, init_pts, init_vals,
               tmin, tmax,
               point_scaler: Scaler, val_scaler: Scaler):
    # Input
    inlet_pts = point_scaler.transform(inlet_pts)
    init_pts = point_scaler.transform(init_pts)
    wall_pts = point_scaler.transform(wall_pts) 
    outlet_pts = point_scaler.transform(outlet_pts)
    inner_pts = point_scaler.transform(inner_pts)

    t_mean_std = torch.tensor([[0, 0, 0, tmin], [0, 0, 0, tmax]], device='cuda', dtype=torch.float32)
    t_scaled = point_scaler.transform(t_mean_std)
    tmin_scaled = t_scaled[0, 3].item()
    tmax_scaled = t_scaled[1, 3].item()

    # Output
    inlet_vals = val_scaler.transform(inlet_vals)
    init_vals = val_scaler.transform(init_vals)

    return (
        (wall_pts, outlet_pts, inner_pts, inlet_pts, inlet_vals, init_pts, init_vals),
        tmin_scaled, tmax_scaled
    )


class BoundarySampler:
    def __init__(self, vtp_file, device):
        """
        Инициализация сэмплера. Принимает файлы *_mesh.vtp с уже посчитанной триангуляцией.
        """
        self.device = device
        mesh = pv.read(vtp_file)
        
        # --- 1. Извлекаем вершины и площади ---
        # Переносим все сразу на GPU для максимальной скорости
        self.vertices = torch.tensor(mesh.points, dtype=torch.float32, device=device)
        
        areas = mesh.cell_data['Area']
        self.total_area = areas.sum()
                
        # Вероятность выбора треугольника пропорциональна его площади
        self.probs = torch.tensor(areas / self.total_area, dtype=torch.float32, device=device)
        
        # --- 2. Извлекаем нормали ячеек ---
        self.normals = torch.tensor(mesh.cell_data['Normals'], dtype=torch.float32, device=device)
        
        # --- 3. Извлекаем индексы вершин для каждого треугольника (Faces) ---
        # В PyVista массив faces имеет вид [3, id1, id2, id3, 3, id1, id2, id3...]
        # Переформатируем его в матрицу (N_triangles, 3)
        faces_raw = mesh.faces.reshape(-1, 4)
        self.faces = torch.tensor(faces_raw[:, 1:], dtype=torch.long, device=device)

    def sample(self, n_points):
        """
        Генерирует n_points равномерно распределенных точек и соответствующих им нормалей.
        """
        # 1. Выбираем индексы треугольников с учетом их площади
        idx = torch.multinomial(self.probs, n_points, replacement=True)
        
        # 2. Получаем вершины выбранных треугольников
        selected_faces = self.faces[idx]
        A = self.vertices[selected_faces[:, 0]]
        B = self.vertices[selected_faces[:, 1]]
        C = self.vertices[selected_faces[:, 2]]
        
        # 3. Получаем нормали для выбранных треугольников
        sampled_normals = self.normals[idx]
        
        # 4. Барицентрическое сэмплирование (равномерно внутри треугольника)
        r1 = torch.rand(n_points, 1, device=self.device)
        r2 = torch.rand(n_points, 1, device=self.device)
        sqrt_r1 = torch.sqrt(r1)
        
        sampled_points = (1 - sqrt_r1) * A + \
                         (sqrt_r1 * (1 - r2)) * B + \
                         (sqrt_r1 * r2) * C
                         
        return sampled_points, sampled_normals
