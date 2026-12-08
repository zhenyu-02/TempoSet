"""CPU unit tests for TempoSet invariance, anti-leakage guarantees, and roundtrip training/eval."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from temposet import (
    FeatureBuilder,
    STAT_NAMES,
    TempoSet,
    blackout,
    jepa_loss,
    objective,
    sample_blackout_channels,
    update_ema,
)
from temposet.data.p12 import fit_train_stats
from temposet.corruptions import verify_test_plans
from temposet.engine import (
    default_training,
    final_test,
    load_checkpoint,
    run_session,
    seed_all,
)


def make_synthetic(n=48, t=12, n_channels=36, num_classes=1, seed=4):
    rng = np.random.default_rng(seed)
    values = rng.lognormal(1.0, 0.4, (n, t, n_channels)).astype("float32")
    mask = rng.random(values.shape) < 0.25
    if n_channels >= 8:
        mask[:, :, -4:] = False
    values = np.where(mask, values, 0.0)
    times = np.broadcast_to(np.linspace(0.0, 48.0, t).astype("float32"), (n, t)).copy()
    if num_classes == 1:
        y = (np.arange(n) % 4 == 0).astype("int64")
    else:
        y = (np.arange(n) % num_classes).astype("int64")
    return dict(values=values, mask=mask, time=times, y=y, ids=np.arange(n).astype(str))


def to_tensors(part):
    return [torch.from_numpy(part[k]) for k in ("values", "mask", "time")]


class TestTempoSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        seed_all(17)
        cls.part = make_synthetic(6)
        cls.stats = fit_train_stats(cls.part)
        cls.model = TempoSet(cls.stats).cpu().eval()

    def assert_exact_outputs(self, first, second):
        with torch.no_grad():
            f1, f2 = self.model.features(*first), self.model.features(*second)
            for key in f1:
                self.assertTrue(torch.equal(f1[key], f2[key]), f"feature mismatch: {key}")
            o1, o2 = self.model(*first), self.model(*second)
            for key in o1:
                self.assertTrue(torch.equal(o1[key], o2[key]), f"output mismatch: {key}")

    def test_exact_p12_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 392_916)

    def test_reference_checksums_are_bundled(self):
        import temposet.corruptions
        reference = Path(temposet.corruptions.__file__).parent / "assets" / "expected_plans_p12_s1.json"
        checksums = json.loads(reference.read_text())
        self.assertEqual(len(checksums), 27)
        self.assertTrue(all(len(value) == 64 for value in checksums.values()))

    def test_real_split1_verification_requires_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                verify_test_plans(self.part, split_id=1, synthetic=False, expected_path=missing)

    def test_deleted_cells_and_timestamps_exact_zero(self):
        v, m, t = to_tensors(self.part)
        t = t[..., None].expand_as(v).clone()
        vp = torch.where(m, v, torch.nan)
        tp = torch.where(m, t, torch.inf)
        self.assert_exact_outputs((v, m, t), (vp, m, tp))
        m2 = m.clone()
        m2[..., :18] = False
        self.assert_exact_outputs(
            (v, m2, t),
            (torch.where(m2, v, -1e20), m2, torch.where(m2, t, -1e20)),
        )

    def test_padding_insert_and_append_exact_zero(self):
        v, m, t = to_tensors(self.part)
        zeros = torch.zeros(v.shape[0], 5, 36, dtype=torch.bool)
        vp = torch.cat((v[:, :4], torch.full_like(zeros, 1e15, dtype=torch.float), v[:, 4:]), 1)
        mp = torch.cat((m[:, :4], zeros, m[:, 4:]), 1)
        tp = torch.cat((t[:, :4], torch.full((len(v), 5), torch.nan), t[:, 4:]), 1)
        self.assert_exact_outputs((v, m, t), (vp, mp, tp))
        self.assert_exact_outputs(
            (vp, mp, tp),
            (
                torch.cat((vp, vp[:, :5] * 0), 1),
                torch.cat((mp, zeros), 1),
                torch.cat((tp, torch.full((len(v), 5), 9999.0)), 1),
            ),
        )

    def test_shared_encode_channels_bit_exact_under_blackout(self):
        v, m, t = to_tensors(self.part)
        f_clean = self.model.features(v, m, t)
        dropped = sample_blackout_channels(f_clean["alive"], 0.3, 0.5)
        f_masked = self.model.features.mask_features(f_clean, dropped)
        m_drop = m & ~dropped[:, None, :]
        v_drop = torch.where(m_drop, v, 0.0)
        with torch.no_grad():
            h_clean = self.model.encode_channels(f_clean)
            o_shared = self.model.forward_from_channels(h_clean, f_masked)
            o_recomp = self.model(v_drop, m_drop, t)
        for k in ("logit", "logit_phys", "logit_miss", "z_phys", "lam"):
            self.assertTrue(torch.equal(o_shared[k], o_recomp[k]), f"shared mismatch: {k}")

    def test_dead_channels_and_all_empty_rows(self):
        v, m, t = to_tensors(self.part)
        m_zero = torch.zeros_like(m)
        with torch.no_grad():
            a = self.model(v, m_zero, t)["logit"]
            changed = copy.deepcopy(self.model)
            changed.channel_emb.add_(10000.0)
            b = changed(v, m_zero, t)["logit"]
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.isfinite(a).all())
        self.assert_exact_outputs((v, m_zero, t), (v[:, :0], m_zero[:, :0], t[:, :0]))

    def test_train_only_stats_and_robust_iqr_outlier_fix(self):
        parts = dict(train=make_synthetic(), val=make_synthetic(12, seed=8), test=make_synthetic(12, seed=9))
        # Inject an extreme pH=735 recording typo in channel 0
        parts["train"]["values"][0, 0, 0] = 735.0
        parts["train"]["mask"][0, 0, 0] = True
        a = fit_train_stats(parts["train"])
        for split in ("val", "test"):
            parts[split]["values"].fill(1e12)
            parts[split]["mask"].fill(True)
        b = fit_train_stats(parts["train"])
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        # True IQR must stay compact (< 5.0) despite the 735.0 outlier
        self.assertLess(float(a["iqr"][0]), 5.0)

    def test_all_ablation_flags_finite_gradients(self):
        v, m, t = to_tensors(self.part)
        y = torch.tensor(self.part["y"]).float()
        for flag in ("use_seq", "use_stat", "use_pair", "use_miss_gate", "use_jepa", "use_set_attn", "use_pma"):
            mdl = TempoSet(self.stats, d_model=32, num_layers=1, **{flag: False}).eval()
            out = mdl(v, m, t)
            loss = objective(out, out, out, y, use_jepa=mdl.use_jepa)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in mdl.parameters() if p.grad is not None))

    def test_multiclass_signed_sensor_support(self):
        part = make_synthetic(16, t=10, n_channels=17, num_classes=8, seed=99)
        part["values"] = part["values"] - 3.0  # signed IMU values
        part["values"] = np.where(part["mask"], part["values"], 0.0)
        stats = fit_train_stats(part)
        mdl = TempoSet(stats, d_model=32, num_layers=1, n_channels=17, signed_log=True, num_classes=8)
        v, m, t = to_tensors(part)
        out = mdl(v, m, t)
        self.assertEqual(tuple(out["logit"].shape), (16, 8))
        loss = objective(out, out, out, torch.tensor(part["y"]), use_jepa=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_ema_parity(self):
        student = TempoSet(self.stats, d_model=32, num_layers=1).eval()
        teacher = copy.deepcopy(student).requires_grad_(False)
        update_ema(teacher, student, 0.0)
        student.requires_grad_(False)
        v, m, t = to_tensors(self.part)
        with torch.no_grad():
            a, b = student(v, m, t), teacher(v, m, t)
        self.assertTrue(torch.equal(a["logit"], b["logit"]))
        self.assertAlmostEqual(float(jepa_loss(a, b)), 0.0, places=6)

    def test_end_to_end_session_and_checkpoint_reload(self):
        parts = dict(train=make_synthetic(32), val=make_synthetic(12, seed=8), test=make_synthetic(12, seed=9))
        stats = fit_train_stats(parts["train"])
        training = default_training()
        training.update(epochs=2, patience=10, batch_size=8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke_run"
            result = run_session(
                parts,
                stats,
                dict(kind="synthetic", split_id=1),
                [dict(name="tiny", d_model=32, num_layers=1)],
                [17],
                out,
                training,
                device="cpu",
                synthetic=True,
            )
            self.assertIn("17", result["seeds"])
            diag = json.loads((out / "seed17/test/diagnostics.json").read_text())
            self.assertEqual(len(diag["rows"]), 27)
            # Reload checkpoint & confirm locked test directory cannot be overwritten
            mdl, _ = load_checkpoint(out / "seed17/tiny/best.pt", device="cpu")
            self.assertEqual(mdl.n_channels, 36)
            with self.assertRaises(FileExistsError):
                final_test(mdl, parts["test"], out / "seed17/test", synthetic=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
