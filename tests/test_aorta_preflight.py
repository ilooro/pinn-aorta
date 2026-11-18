import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from examples.navier_stokes_aorta.run_train import prepare_paths
from examples.wall_distance.integration import initialize_aorta_model
from examples.wall_distance.model import WallDistanceModel
from multipinn.trainer import Trainer


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "multipinn/examples/navier_stokes_aorta/configs/config_long.yaml"


class AortaPreflightTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".aorta-preflight-", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        torch.save({"mean": torch.zeros(4), "std": torch.ones(4)}, self.folder / "scaler.pth")
        distance = WallDistanceModel([0., 0., 0.], 1., width=8, depth=2)
        torch.save({"model_spec": distance.specification(), "model_state_dict": distance.state_dict()},
                   self.folder / "distance.pt")

    def config(self):
        cfg = OmegaConf.load(CONFIG)
        # Tests are independent of local CFD data and trained distance checkpoints.
        cfg.paths.data_path = str(self.folder.relative_to(ROOT))
        cfg.paths.index_dir = "${paths.data_path}"
        cfg.paths.path_pnt_sc = "${paths.data_path}/scaler.pth"
        cfg.paths.path_val_sc = "${paths.data_path}/scaler.pth"
        cfg.paths.wall_distance_checkpoint = "${paths.data_path}/distance.pt"
        return cfg

    def test_paths_preserve_explicit_output_directories(self):
        plain, wall = self.config(), self.config()
        plain.paths.wall_distance_checkpoint = None
        plain.paths.save_dir = "aorta_res/fourier_manual"
        wall.paths.save_dir = "aorta_res/wall_distance_manual"
        prepare_paths(plain)
        prepare_paths(wall)
        self.assertEqual(Path(plain.paths.save_dir), ROOT / "aorta_res/fourier_manual")
        self.assertEqual(Path(wall.paths.save_dir), ROOT / "aorta_res/wall_distance_manual")
        self.assertNotEqual(plain.paths.save_dir, wall.paths.save_dir)
        self.assertEqual(plain.paths.data_path, wall.paths.data_path)
        for name in ("data_path", "path_pnt_sc", "wall_distance_checkpoint"):
            self.assertTrue(Path(wall.paths[name]).is_absolute())

    def test_continuous_inlet_inherits_training_settings(self):
        with initialize_config_dir(config_dir=str(CONFIG.parent), version_base=None):
            base = compose(config_name="config_long")
            continuous = compose(config_name="config_continuous_inlet")
        self.assertEqual(continuous.inlet.mode, "continuous")
        self.assertIsNone(continuous.paths.wall_distance_checkpoint)
        self.assertNotEqual(continuous.paths.save_dir, base.paths.save_dir)
        for field in ("model", "problem", "optimizer", "scheduler", "regularization", "generator", "trainer"):
            self.assertEqual(continuous[field], base[field])

    def test_missing_checkpoint_fails_before_loading_data(self):
        cfg = self.config()
        cfg.paths.wall_distance_checkpoint = "missing-distance-preflight.pt"
        with self.assertRaisesRegex(FileNotFoundError, "wall_distance_checkpoint"):
            prepare_paths(cfg)

    def test_geometry_chain_rule_and_frozen_optimizer_parameters(self):
        cfg = self.config()
        prepare_paths(cfg)
        cfg.model.params.hidden_layers = [8, 8]
        cfg.model.params.encoding_dim = 8
        model = initialize_aorta_model(cfg)
        points = torch.zeros((4, 4), requires_grad=True)
        distance = model.distance_model(points[:, :3] * model.point_std + model.point_mean)
        first = torch.autograd.grad(distance.sum(), points, create_graph=True)[0]
        second = torch.autograd.grad(first[:, 0].sum(), points)[0]
        self.assertTrue(torch.isfinite(second).all())
        self.assertGreater(first[:, :3].abs().max().item(), 0)
        self.assertTrue((first[:, 3] == 0).all())
        model(points).square().mean().backward()
        self.assertTrue(all(p.grad is None for p in model.distance_model.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.flow_model.parameters()))

    def test_batch_accumulation_matches_mean_objective(self):
        # Below clipping threshold: SGD must see grad(mean([w^2, (w-1)^2])) = 1.
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.)
        pinn = SimpleNamespace(model=model, conditions=[], select_batch=lambda _: None)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)

        def loss(trainer):
            value = (model.weight.sum() - trainer.current_batch).square()
            return value, value.reshape(1)

        trainer = Trainer(pinn, optimizer, None, num_batches=2, calc_loss=loss)
        trainer.total_loss = 0
        trainer.epoch_loss_detailed = 0
        trainer._train_batches()
        self.assertAlmostEqual(model.weight.item(), .9, places=6)
        self.assertAlmostEqual(trainer.total_loss.item(), .5, places=6)


if __name__ == "__main__":
    unittest.main()
