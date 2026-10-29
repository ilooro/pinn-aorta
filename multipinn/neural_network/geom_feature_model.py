import torch
import torch.nn as nn
from typing import Callable, List
import torch.nn.functional as F

class ScaledTrigV(nn.Module):
    """Применяет тригонометрическую функцию с заданными частотами."""
    def __init__(self, trig_func: Callable, frequencies: List[float]):
        super().__init__()
        self.trig_func = trig_func
        # Частоты применяются к уже нормализованным данным
        self.register_buffer('frequencies', torch.tensor(frequencies, dtype=torch.float32))

    def forward(self, x):
        return self.trig_func(2.0 * torch.pi * x * self.frequencies)


class MultiFeatureEncoding(nn.Module):
    def __init__(
        self, 
        pt_file_path: str, 
        p_mean: List[float], # Среднее от point_scaler (первые 3 элемента: x, y, z)
        p_std: List[float],  # Std от point_scaler (первые 3 элемента: x, y, z)
    ):
        super().__init__()
        
        # 2. Параметры Z-нормализации пространства (чтобы вернуть физические X, Y, Z)
        self.register_buffer('p_mean', torch.tensor(p_mean, dtype=torch.float32))
        self.register_buffer('p_std', torch.tensor(p_std, dtype=torch.float32))

        # 3. Загрузка SDF сетки прямо в модель
        grid_data = torch.load(pt_file_path, map_location='cuda', weights_only=False) # Загружаем на CPU, PyTorch сам перенесет буферы на GPU при model.to('cuda')
        self.register_buffer('sdf_tensor', grid_data['sdf_tensor'].unsqueeze(0).unsqueeze(0))
        bounds = grid_data['bounds']
        self.register_buffer('b_min', torch.tensor([bounds[0], bounds[2], bounds[4]], dtype=torch.float32))
        self.register_buffer('b_max', torch.tensor([bounds[1], bounds[3], bounds[5]], dtype=torch.float32))
        
        # 4. Частоты
        self.vector_functions = nn.ModuleList([
            ScaledTrigV(torch.sin, frequencies=[0.5, 0.5, 0.5, 1.0]),
            ScaledTrigV(torch.cos, frequencies=[0.5, 0.5, 0.5, 1.0]),
            ScaledTrigV(torch.sin, frequencies=[1.0, 1.0, 1.0, 2.0]),
            ScaledTrigV(torch.cos, frequencies=[1.0, 1.0, 1.0, 2.0]),
            ScaledTrigV(torch.sin, frequencies=[2.0, 2.0, 2.0, 4.0]),
            ScaledTrigV(torch.cos, frequencies=[2.0, 2.0, 2.0, 4.0]),
        ])

    def forward(self, x):
        # === ВЫЧИСЛЕНИЕ SDF ВНУТРИ ГРАФА ===
        # Шаг 1: Возвращаем координатам физический масштаб
        physical_coords = x[:, :3] * self.p_std + self.p_mean
        
        # Шаг 2: Переводим физические координаты в систему координат сетки [-1, 1]
        norm_points = (physical_coords - self.b_min) / (self.b_max - self.b_min)
        grid_coords = norm_points * 2.0 - 1.0
        grid_coords = grid_coords.view(1, -1, 1, 1, 3).flip(-1)
        
        # Шаг 3: Интерполируем расстояние (Autograd теперь видит связь с spatial_coords!)
        distance = F.grid_sample(self.sdf_tensor, grid_coords, align_corners=True, padding_mode='border').view(-1, 1)
        
        features = [x, x ** 2]
        
        for f in self.vector_functions:
            features.append(f(x))
                
        # Экспонента от расстояния
        features.append(distance)
        features.append(torch.exp(250. * distance))
        
        return torch.hstack(features)


class MultiFeatureNetwork(nn.Module):
    def __init__(
            self,
            input_dim: int, # Теперь сюда нужно передавать 5
            output_dim: int,
            hidden_layers: List[int],
            pt_file_path: str, 
            p_mean: List[float],
            p_std: List[float],
    ):
        super().__init__()

        encoding = MultiFeatureEncoding(
            pt_file_path=pt_file_path, 
            p_mean=p_mean,
            p_std=p_std
        )
        
        # Автоматически вычисляем размер тензора после извлечения признаков
        dummy_input = torch.zeros((1, input_dim))
        encoded_features_dim = encoding(dummy_input).shape[1]

        layers = [
            encoding,
            nn.Sequential(
                nn.Linear(encoded_features_dim, hidden_layers[0]), 
                nn.GELU()
            ),
        ]

        for layer, next_layer in zip(hidden_layers[:-1], hidden_layers[1:]):
            layers.append(nn.Sequential(nn.Linear(layer, next_layer), nn.GELU()))

        layers.append(nn.Linear(hidden_layers[-1], output_dim))

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)
        return x