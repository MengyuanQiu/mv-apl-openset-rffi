from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rfbench.common import instance_zscore_iq
from rfbench.h5io import PortableH5Writer
from rfexp.augment import RFAugment, vectorized_circular_shift
from rfexp.data import (
    BalancedPairBatchSampler,
    H5Metadata,
    IndexedSignalDataset,
    PositivePairDataset,
)
from rfexp.losses import (
    prototype_margin_loss,
    supervised_contrastive,
    weighted_positive_contrastive,
)
from rfexp.metrics import device_macro_metrics, open_set_metrics
from rfexp.models import ARPLModel, build_model
from rfexp.train import _method_loss, _resolve_training_schedule


def _row(sample: str, group: str, device: str, role: str, partition: str, view: str) -> dict[str, str]:
    return {
        "dataset": "synthetic",
        "sample_id": sample,
        "group_id": group,
        "device_id": device,
        "device_role": role,
        "domain_id": "D_source_indoor" if partition in {"train", "val", "prototype"} else "D0_indoor_block",
        "partition": partition,
        "source_path": "../data/source.bin",
        "source_locator": f"{device}_{view}_slice_1.mat",
        "start": "0",
        "length": "64",
        "sample_sha256": hashlib.sha256(sample.encode("utf-8")).hexdigest(),
        "split_version": "test-v1",
    }


class RFExpDataTests(unittest.TestCase):
    def test_balanced_pairs_are_known_cross_group_and_prefer_cross_view(self) -> None:
        rows = []
        for device in ("d1", "d2"):
            for index, view in enumerate(("IN_S0", "IN_S1", "IN_S2")):
                rows.append(_row(f"{device}-train-{index}", f"{device}-g{index}", device, "known", "train", view))
            rows.append(_row(f"{device}-val", f"{device}-val-g", device, "known", "val", "IN_S0"))
            rows.append(_row(f"{device}-proto", f"{device}-proto-g", device, "known", "prototype", "IN_S1"))
        rng = np.random.RandomState(9)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pairs.h5"
            with PortableH5Writer(
                path,
                rows,
                64,
                dataset_name="synthetic",
                schema_version="rfbench-h5-v1",
                manifest_sha256="0" * 64,
                preprocessing_sha256="1" * 64,
                compression="lzf",
                compression_level=4,
                chunk_samples=4,
                write_batch_size=4,
                selection_mode="unit-test",
                force=False,
            ) as writer:
                for row in rows:
                    writer.append(row, instance_zscore_iq(rng.normal(size=(2, 64))))
            metadata = H5Metadata(path, "drone")
            dataset = PositivePairDataset(metadata)
            sampler = BalancedPairBatchSampler(dataset, 2, 1, 3, seed=42, epoch=0)
            for requests in sampler:
                self.assertEqual({request[2] for request in requests}, {0, 1})
                for anchor, pair, label in requests:
                    self.assertEqual(metadata.labels[anchor], label)
                    self.assertEqual(metadata.labels[pair], label)
                    self.assertNotEqual(metadata.group_ids[anchor], metadata.group_ids[pair])
                    self.assertNotEqual(metadata.view_ids[anchor], metadata.view_ids[pair])
                scalar_rows = [dataset[request] for request in requests]
                batch_rows = dataset.__getitems__(requests)
                self.assertEqual(len(scalar_rows), len(batch_rows))
                for scalar, batched in zip(scalar_rows, batch_rows):
                    self.assertTrue(torch.equal(scalar["x_a"], batched["x_a"]))
                    self.assertTrue(torch.equal(scalar["x_b"], batched["x_b"]))
                    for key in ("y", "anchor_index", "pair_index", "view_a", "view_b"):
                        self.assertEqual(scalar[key], batched[key])
            indexed = IndexedSignalDataset(metadata, np.arange(len(rows), dtype=np.int64))
            positions = [3, 0, 3, 2]
            scalar_indexed = [indexed[position] for position in positions]
            batch_indexed = indexed.__getitems__(positions)
            for scalar, batched in zip(scalar_indexed, batch_indexed):
                self.assertTrue(torch.equal(scalar["x"], batched["x"]))
                self.assertEqual(scalar["y"], batched["y"])
                self.assertEqual(scalar["index"], batched["index"])
            indexed.close()
            dataset.close()


class RFExpModelTests(unittest.TestCase):
    def test_probe_honors_requested_optimizer_steps_above_formal_epoch(self) -> None:
        train_cfg = {"epochs": 200, "optimizer_updates_per_epoch": 42}
        self.assertEqual(
            _resolve_training_schedule(train_cfg, False, True, 100),
            (1, 100),
        )
        self.assertEqual(
            _resolve_training_schedule(train_cfg, False, False, 100),
            (1, 42),
        )

    def test_vectorized_circular_shift_matches_rowwise_roll(self) -> None:
        x = torch.arange(5 * 2 * 17, dtype=torch.float32).reshape(5, 2, 17)
        shifts = torch.tensor([-4, 0, 1, 8, 19], dtype=torch.long)
        expected = torch.stack(
            [
                torch.roll(x[row], shifts=int(shifts[row]), dims=1)
                for row in range(len(x))
            ],
            dim=0,
        )
        actual = vectorized_circular_shift(x, shifts)
        self.assertTrue(torch.equal(actual, expected))

    def test_all_models_and_losses_are_finite(self) -> None:
        model_cfg = {"embedding_dim": 16, "base_dim": 8, "dropout": 0.0}
        x = torch.randn(4, 2, 64)
        labels = torch.tensor([0, 0, 1, 1])
        for method in ("ce", "aopl", "mvapl", "arpl"):
            method_cfg = {
                "reciprocal_points_per_class": 1,
                "temperature": 1.0,
                "radius_init": 0.0,
            }
            model = build_model(method, 2, model_cfg, method_cfg)
            features, logits = model(x)
            self.assertEqual(tuple(features.shape), (4, 16))
            self.assertEqual(tuple(logits.shape), (4, 2))
            self.assertTrue(torch.isfinite(features).all())
            self.assertTrue(torch.isfinite(logits).all())
            if isinstance(model, ARPLModel):
                self.assertTrue(torch.isfinite(model.head.radius_loss(features, labels)))
        views = torch.randn(4, 2, 16)
        self.assertTrue(torch.isfinite(supervised_contrastive(views, labels, 0.1)))
        self.assertTrue(torch.isfinite(prototype_margin_loss(views, labels, 0.1)))
        half_views = torch.randn(4, 2, 16, dtype=torch.float16, requires_grad=True)
        flat_half_views = half_views.reshape(8, 16)
        repeated_labels = labels[:, None].expand(4, 2).reshape(-1)
        view_ids = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
        augmented_flags = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        amp_sensitive_losses = (
            supervised_contrastive(half_views, labels, 0.1),
            prototype_margin_loss(half_views, labels, 0.1),
            weighted_positive_contrastive(
                flat_half_views,
                repeated_labels,
                view_ids,
                augmented_flags,
                0.1,
            ),
        )
        for amp_loss in amp_sensitive_losses:
            self.assertEqual(amp_loss.dtype, torch.float32)
            self.assertTrue(torch.isfinite(amp_loss))
        sum(amp_sensitive_losses).backward()
        self.assertIsNotNone(half_views.grad)
        self.assertTrue(torch.isfinite(half_views.grad).all())
        augmented = RFAugment(
            {
                "phase_probability": 1.0,
                "amplitude_probability": 1.0,
                "amplitude_range": [0.9, 1.1],
                "cfo_probability": 1.0,
                "cfo_range": [-0.01, 0.01],
                "awgn_probability": 1.0,
                "snr_db_range": [20.0, 30.0],
                "shift_probability": 1.0,
                "shift_samples": {"wisig": 1},
            },
            "wisig",
        )(x)
        self.assertEqual(tuple(augmented.shape), tuple(x.shape))
        self.assertTrue(torch.isfinite(augmented).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the AMP regression")
    def test_mvapl_method_loss_under_cuda_amp(self) -> None:
        device = torch.device("cuda")
        model = build_model(
            "mvapl",
            2,
            {"embedding_dim": 16, "base_dim": 8, "dropout": 0.0},
            {},
        ).to(device)
        batch = {
            "x_a": torch.randn(4, 2, 64),
            "x_b": torch.randn(4, 2, 64),
            "y": torch.tensor([0, 0, 1, 1]),
            "view_a": ["v0", "v1", "v0", "v1"],
            "view_b": ["v1", "v0", "v1", "v0"],
        }
        augmenter = RFAugment(
            {
                "phase_probability": 0.0,
                "amplitude_probability": 0.0,
                "amplitude_range": [1.0, 1.0],
                "cfo_probability": 0.0,
                "cfo_range": [0.0, 0.0],
                "awgn_probability": 0.0,
                "snr_db_range": [30.0, 30.0],
                "shift_probability": 0.0,
                "shift_samples": {"wisig": 0},
            },
            "wisig",
        )
        method_cfg = {
            "temperature": 0.07,
            "proto_margin": 0.1,
            "ce_aug_weight": 0.5,
            "w_supcon": 0.1,
            "w_proto_margin": 0.05,
            "consistency_weight": 0.05,
        }
        with torch.cuda.amp.autocast(enabled=True):
            loss, metrics = _method_loss("mvapl", model, batch, device, method_cfg, augmenter)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))


class RFExpMetricTests(unittest.TestCase):
    def test_open_set_metrics(self) -> None:
        known_scores = np.asarray([0.9, 0.8, 0.7, 0.6])
        unknown_scores = np.asarray([0.4, 0.3, 0.2, 0.1])
        labels = np.asarray([0, 0, 1, 1])
        predictions = labels.copy()
        result = open_set_metrics(known_scores, unknown_scores, labels, predictions, 0.55)
        self.assertAlmostEqual(result["auroc"], 1.0)
        self.assertAlmostEqual(result["closed_macro_acc"], 1.0)
        macro = device_macro_metrics(
            known_scores,
            unknown_scores,
            np.asarray(["u1", "u1", "u2", "u2"]),
            labels,
            predictions,
            0.55,
        )
        self.assertEqual(macro["unknown_device_count"], 2)
        self.assertAlmostEqual(macro["auroc"], 1.0)


if __name__ == "__main__":
    unittest.main()
