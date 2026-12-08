"""Tests de l'étape 8 : familles de features, configurations et ligne de commande."""
import unittest

from main import build_parser, options_from_args
from src.data_loader import DS1, DS2, DS2_STRICT, patient_id
from src.pipeline import FAMILIES, config_key, family_of, select_features

COLUMNS = ["rr_prev", "rr_prev_local_ratio", "lead1_mean", "lead1_kurtosis", "lead1_qrs_half_width_ms",
           "lead1_psd_low_ratio", "lead1_spectral_entropy", "lead1_dwt_a4_ratio", "lead1_stft_temporal_cv",
           "lead1_cwt_mid_ratio", "lead2_qrs_area_mv_s"]


class TestPipeline(unittest.TestCase):
    def test_family_of(self):
        expected = ["rr", "rr", "stats", "stats", "morpho", "welch", "welch", "dwt", "stft", "cwt", "morpho"]
        self.assertEqual([family_of(c) for c in COLUMNS], expected)

    def test_select_features(self):
        self.assertEqual(select_features(COLUMNS, "all"), COLUMNS)
        self.assertEqual(select_features(COLUMNS, ["rr"]), ["rr_prev", "rr_prev_local_ratio"])
        everything = select_features(COLUMNS, list(FAMILIES))
        self.assertEqual(sorted(everything), sorted(COLUMNS))
        with self.assertRaises(ValueError):
            select_features(COLUMNS, ["inconnue"])

    def test_config_key(self):
        self.assertEqual(config_key(), config_key("MLII", {"norm": "zscore"}, {"pre": 0.25}))
        self.assertNotEqual(config_key(), config_key("MLII", {"norm": "minmax"}))
        self.assertNotEqual(config_key(), config_key("both"))

    def test_parser_defaults(self):
        args = build_parser().parse_args([])
        prep, seg = options_from_args(args)
        self.assertEqual(config_key(args.lead, prep, seg), config_key())
        args = build_parser().parse_args(["--norm", "minmax", "--no-align", "--model", "rf", "xgb"])
        prep, seg = options_from_args(args)
        self.assertEqual(prep["norm"], "minmax")
        self.assertFalse(seg["align"])
        self.assertEqual(args.model, ["rf", "xgb"])

    def test_patients(self):
        self.assertEqual(patient_id("202"), "201")
        self.assertEqual(patient_id(105), "105")
        self.assertEqual(len(DS2_STRICT), 21)
        self.assertNotIn("202", DS2_STRICT)
        shared = {patient_id(r) for r in DS1} & {patient_id(r) for r in DS2}
        self.assertEqual(shared, {"201"})
        self.assertFalse({patient_id(r) for r in DS1} & {patient_id(r) for r in DS2_STRICT})


if __name__ == "__main__":
    unittest.main()
