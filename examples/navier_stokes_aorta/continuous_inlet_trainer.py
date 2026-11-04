"""Example-specific point refresh; the shared trainer remains unchanged."""
from multipinn.trainer import Trainer


class ContinuousInletTrainer(Trainer):
    def __init__(self, *args, inlet_resample_period=1, **kwargs):
        if int(inlet_resample_period) != inlet_resample_period or inlet_resample_period < 1:
            raise ValueError("inlet_resample_period must be a positive integer")
        self.inlet_resample_period = int(inlet_resample_period)
        self.inlet_refresh_count = 0
        super().__init__(*args, **kwargs)

    def _train_epoch(self):
        # Epoch zero and global refresh epochs already update every condition.
        if (self.current_epoch > 0
                and self.current_epoch % self.inlet_resample_period == 0
                and self.current_epoch % self.update_grid_every != 0):
            self.pinn.conditions[0].update_points(model=self.pinn.model)
            self.inlet_refresh_count += 1
        return super()._train_epoch()
