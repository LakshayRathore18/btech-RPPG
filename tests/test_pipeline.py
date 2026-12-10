import unittest

import cv2
import numpy as np
from scipy.signal import sosfiltfilt

import config as cfg
from main import predict_windows
from pipeline.stage02_superpixel_segmentation import connected_labels, segment_frame
from pipeline.stage03_rgb_extraction import reduce_rgb
from pipeline.stage04_colour_grouping import calibrate, fit_centres, memberships, pool
from pipeline.stage05_temporal_signals import build_signals
from pipeline.stage06_pos_signal_extraction import extract_pos, filter_sections, postfilter
from pipeline.stage07_frequency_analysis import Window, group_spectrum, plan_windows
from pipeline.stage08_spectral_aggregation import aggregate_spectra
from pipeline.stage09_heart_rate_estimation import estimate, select_peak
from pipeline.stage10_evaluation import contact_fft, evaluation_metrics, parse_reference


class SpatialTests(unittest.TestCase):
    def test_slic_partition_and_connected_components(self):
        labels, size = segment_frame(np.random.default_rng(81).integers(0, 256, (64, 96, 3), dtype=np.uint8))
        self.assertEqual(size, 6)
        self.assertEqual(labels.shape, (64, 96))
        np.testing.assert_array_equal(np.unique(labels), np.arange(labels.max() + 1))
        for i in np.unique(labels):
            self.assertEqual(cv2.connectedComponents((labels == i).astype("uint8"), connectivity=4)[0], 2)
        np.testing.assert_array_equal(connected_labels(np.array([[3, 8], [8, 3]], np.int32)), [[0, 2], [3, 1]])

    def test_rgb_channel_order_and_area_conservation(self):
        frame = np.array([[[0, 5, 10], [2, 7, 12]], [[3, 21, 34], [4, 25, 38]]], dtype=np.uint8)
        area, rgb, error = reduce_rgb(frame, np.array([[0, 0], [1, 1]]))
        np.testing.assert_array_equal(area, [2, 2])
        np.testing.assert_array_equal(rgb, [[11, 6, 1], [36, 23, 3.5]])
        self.assertLessEqual(error, cfg.RGB_ATOL)

    def test_invalid_spatial_inputs(self):
        with self.assertRaises(ValueError):
            segment_frame(np.zeros((2, 2, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            reduce_rgb(np.zeros((2, 2, 3), dtype=np.uint8), np.array([[0, -1], [0, 0]]))


class ColourTests(unittest.TestCase):
    def test_centres_and_memberships(self):
        rng = np.random.default_rng(19)
        rgb, area = rng.uniform(25, 195, (160, 3)), rng.integers(2, 22, 160)
        expected = fit_centres(rgb, area)
        order = rng.permutation(len(rgb))
        np.testing.assert_array_equal(fit_centres(rgb[order], area[order]), expected)
        self.assertEqual(len(expected), 8)
        weights = memberships(rgb, expected)
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12, rtol=0)
        delta = rgb[:, None] / rgb.sum(axis=1)[:, None, None] - expected
        direct = np.exp(-(delta**2).sum(axis=2) / (2 * cfg.SIGMA**2))
        np.testing.assert_allclose(weights, direct / direct.sum(axis=1, keepdims=True),
                                   atol=1e-12, rtol=0)

    def test_temporal_rgb_missing_and_mass(self):
        rgb = np.array([[130., 80., 40.], [20., 130., 70.], [0., 0., 0.]])
        area = np.array([49, 49, 2])
        frames = [(rgb, area), (rgb[:1], area[:1])]
        t = np.array([0., 1.])
        centres, n = calibrate(frames, t)
        self.assertEqual(n, 2)
        signals = build_signals(frames, centres, 100)
        self.assertTrue(signals.valid[0].all())
        self.assertFalse(signals.valid[1].any())
        np.testing.assert_allclose(signals.area.sum(axis=1) + signals.excluded_pixels, [100, 49], atol=1e-8)
        permuted = pool(rgb[::-1], area[::-1], centres, 100)
        np.testing.assert_array_equal(permuted[0], signals.rgb[0])


class SignalTests(unittest.TestCase):
    def test_pos_one_block_matches_direct_formula(self):
        t = np.arange(48) / 30
        rgb = [100., 115., 125.] + np.sin(2 * np.pi * 1.5 * t)[:, None] * [.17, .75, -.18]
        result = extract_pos(rgb, 30, diagnostic_start=0)
        norm = rgb / rgb.mean(axis=0)
        r, g, b = norm.T
        projection, _ = filter_sections(30)
        first, second = sosfiltfilt(projection, [g - b, -2*r + g + b], axis=-1, padlen=21)
        alpha = first.std() / second.std()
        direct = first + alpha * second
        np.testing.assert_allclose(result.overlap_added, direct - direct.mean(), atol=1e-13, rtol=0)
        self.assertAlmostEqual(result.block.alpha, alpha, 13)
        np.testing.assert_array_equal(result.count, 1)

    def test_filter_edges_and_missing_rgb(self):
        t = np.arange(160) / 30
        signal = np.sin(2 * np.pi * 1.5 * t)
        signal[43:55] = np.nan
        _, final = filter_sections(30)
        result, edge = postfilter(signal, final)
        self.assertTrue(np.isnan(result[:55]).all())
        self.assertTrue(np.isfinite(result[55:]).all())
        self.assertEqual(edge[55], 0)
        self.assertEqual(edge[-1], 0)
        rgb = 100. + np.column_stack((signal, 2*signal, -signal))
        out = extract_pos(rgb, 30)
        self.assertTrue(np.isnan(out.overlap_added[43:55]).all())
        self.assertFalse(out.admission[43:55].any())

    def test_frequency_peak_weights_and_bpm(self):
        t = np.arange(600) / 30.
        status, spectrum = group_spectrum(np.sin(2*np.pi*1.5*t), 30.)
        self.assertEqual(status, "valid_psd")
        self.assertEqual(spectrum.peak["peak_hz"], 1.5)
        self.assertAlmostEqual(spectrum.common.sum(), 1)
        _, other = group_spectrum(np.sin(2*np.pi*1.5*t) + .35*np.sin(2*np.pi*1.8*t), 30.)
        window = Window("primary", 0, 0., 20., 0, 600)
        clock = np.column_stack((t, t))
        result = aggregate_spectra(window, clock, {0: (spectrum, slice(0, 600)), 1: (other, slice(5, 598))})
        self.assertAlmostEqual(sum(result.weights.values()), 1.)
        expected = (1 + spectrum.concentration) / (2 + spectrum.concentration + other.concentration)
        self.assertAlmostEqual(result.weights[0], expected)
        np.testing.assert_allclose(result.power, expected*spectrum.common + (1-expected)*other.common)
        self.assertAlmostEqual(estimate(window, result, 2)["predicted_bpm"], 90.)
        self.assertIsNone(estimate(window, aggregate_spectra(window, clock, {0: (spectrum, slice(0, 600))}), 1)
                          ["predicted_bpm"])
        tied = select_peak(np.arange(5.), np.array([0., 2., 0., 2., 0.]))
        self.assertEqual(tied["reason"], "tied_dominant_bins")
        edge = select_peak(np.arange(5.), np.array([3., 2., 0., 2., 0.]))
        self.assertEqual(edge["reason"], "band_edge")

    def test_clock_and_half_open_window(self):
        t = np.arange(600) / 25.
        clock = np.column_stack((t,t))
        windows, ignored = plan_windows(clock, 25.)
        self.assertEqual([(w.grid, w.first, w.stop) for w in windows],
                         [("primary", 0, 500), ("secondary", 25, 525)])
        self.assertTrue(ignored)
        primary_only, _ = plan_windows(clock, 25., primary_only=True)
        self.assertEqual(primary_only, windows[:1])
        clock[85, 0] += .01
        with self.assertRaises(ValueError):
            plan_windows(clock, 25.)

    def test_clean_pulse_and_coherent_nuisance(self):
        t = np.arange(900) / 30.
        clock = np.column_stack((t,t))
        bases = np.array([[168.,113.,85.],[159.,107.,81.],[73.,107.,145.],[106.,149.,86.]])
        area = np.array([15.,15.,30.,40.])
        for hz, vector, expected in ((1.5, [.17, .75, -.18], 89.4),
                                     (1.12, [3.5, -.6, 2.6], 67.8)):
            data = bases + np.sin(2*np.pi*hz*t)[:, None, None]*np.array(vector)
            frames = [(rgb, area) for rgb in data]
            centres, _ = calibrate(frames, t)
            signals = build_signals(frames, centres, 100)
            pulses = [extract_pos(rgb, 30.) for rgb in signals.rgb.transpose(1, 0, 2)]
            windows, _ = plan_windows(clock, 30.)
            rows, _, _ = predict_windows(windows[:1], clock, signals, pulses, 30.)
            self.assertAlmostEqual(rows[0]["predicted_bpm"], expected)


class EvaluationTests(unittest.TestCase):
    def test_reference_clock_and_spectrum(self):
        t = np.arange(550) / 25.
        waves = np.sin(2*np.pi*1.5*t)
        string = "\n".join(" ".join(map(str, row)) for row in (waves, np.zeros(len(t)), t + 11.))
        clock, values, fs, meta = parse_reference(string)
        self.assertEqual(meta["contact_origin_seconds"], 11.)
        self.assertAlmostEqual(contact_fft(clock, values, 0., 20., fs)[0], 90., delta=.2)
        self.assertEqual(contact_fft(clock, values, 5., 25., fs)[1], "outside_reference_support")
        keep = (clock <= 1) | (clock >= 1.5)
        self.assertEqual(contact_fft(clock[keep], values[keep], 0., 20., fs)[1],
                         "reference_gap_exceeds_limit")
        with self.assertRaises(ValueError):
            parse_reference("0 1\n2 3\n0 40")

    def test_metrics_keep_planned_denominator(self):
        rows = [dict(grid="primary", predicted_bpm=estimate, reference_bpm=reference, signed_error_bpm=err)
                for estimate, reference, err in ((80, 83, -3), (84, 81, 3), (86, None, None), (None, 86, None))]
        primary = evaluation_metrics(rows)[0]
        self.assertEqual(primary["planned"], 4)
        self.assertEqual(primary["jointly_supported"], 2)
        self.assertEqual(primary["prediction_coverage"], .75)
        self.assertEqual(primary["within_5_fraction_planned"], .5)
        self.assertEqual(primary["mae_bpm"], 3)
        self.assertEqual(primary["rmse_bpm"], 3)
        self.assertEqual(primary["bias_bpm"], 0)
