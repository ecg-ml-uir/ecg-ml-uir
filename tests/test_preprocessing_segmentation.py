"""Tests numériques sur signaux artificiels ; aucune donnée clinique nécessaire."""
import unittest
import numpy as np

from src.preprocessing import filter_ecg, normalize_ecg, preprocess_ecg, power_spectrum
from src.segmentation import align_r_peaks, compute_rr_intervals, extract_windows, segment_beats


class PreprocessingTests(unittest.TestCase):
    def test_filter_preserves_10hz_attenuates_60hz(self):
        fs = 360
        t = np.arange(10*fs)/fs
        raw = np.sin(2*np.pi*10*t) + .5*np.sin(2*np.pi*60*t) + .3*np.sin(2*np.pi*.2*t)
        filtered = filter_ecg(raw, fs)
        f, p = power_spectrum(raw, fs)
        _, q = power_spectrum(filtered, fs)
        i, j = np.argmin(abs(f-10)), np.argmin(abs(f-60))
        self.assertGreater(q[i]/p[i], .95)
        self.assertLess(q[j]/p[j], .02)
        self.assertEqual(np.argmax(filtered[360:396]), np.argmax(np.sin(2*np.pi*10*t)[360:396]))

    def test_normalization_and_two_leads(self):
        x = np.column_stack((np.arange(100.), np.ones(100)))
        z = normalize_ecg(x)
        np.testing.assert_allclose(z.mean(axis=0), [0,0], atol=1e-12)
        np.testing.assert_allclose(z.std(axis=0), [1,0])
        mm = normalize_ecg(x, 'minmax')
        np.testing.assert_allclose(mm.min(axis=0), [0,0])
        np.testing.assert_allclose(mm.max(axis=0), [1,0])

    def test_median_baseline_and_shapes(self):
        fs = 360; t = np.arange(8*fs)/fs
        x = np.column_stack((2+np.sin(2*np.pi*12*t), -3+2*np.sin(2*np.pi*12*t)))
        for baseline in ('median','highpass','none'):
            p = preprocess_ecg(x, fs, baseline=baseline)
            self.assertEqual(p.normalized.shape, x.shape)
            np.testing.assert_allclose(p.raw, p.corrected+p.baseline)
            np.testing.assert_allclose(p.normalized.mean(axis=0), [0,0], atol=1e-10)
        self.assertLess(abs(preprocess_ecg(x, fs).corrected.mean(axis=0)).max(), .1)


class SegmentationTests(unittest.TestCase):
    def test_alignment_positive_negative_and_collision(self):
        x = np.zeros(800); x[104]=2; x[295]=-4; x[502]=9
        np.testing.assert_array_equal(align_r_peaks(x,[100,300,500,510],360),[104,295,502,510])

    def test_window_size_at_multiple_fs(self):
        for fs in (200,360,500):
            x = np.arange(4*fs)
            beats, valid, time = extract_windows(x,[10,fs,3*fs],fs)
            np.testing.assert_array_equal(valid,[False,True,True])
            self.assertEqual(beats.shape,(2,round(.25*fs)+round(.45*fs)))
            self.assertEqual(time[round(.25*fs)],0)
            self.assertEqual(beats[0,round(.25*fs)],fs)

    def test_rr(self):
        rr=compute_rr_intervals([100,200,350,400],100,local_window=2)
        np.testing.assert_allclose(rr['rr_prev'],[np.nan,1,1.5,.5],equal_nan=True)
        np.testing.assert_allclose(rr['rr_next'],[1,1.5,.5,np.nan],equal_nan=True)
        np.testing.assert_allclose(rr['rr_local'],[np.nan,1,1.25,1.],equal_nan=True)
        self.assertAlmostEqual(rr['rr_prev_next_ratio'][2],3.)
        self.assertTrue(np.isnan(rr['rr_prev'][0]))

    def test_classes_edges_rr_and_alignment(self):
        x=np.zeros(1200); x[[20,300,500,700,1100]]=1
        samples=[20,100,295,500,700,1100]; symbols=['N','+','A','Q','V','F']
        b=segment_beats(x,samples,symbols,360,alignment_signal=x,filtered_signal=x)
        np.testing.assert_array_equal(b.samples,[295,700])
        np.testing.assert_array_equal(b.r_peaks,[300,700])
        np.testing.assert_array_equal(b.labels,[1,1])
        self.assertEqual(b.beats.shape,(2,252))
        self.assertEqual(b.excluded_q,1)
        self.assertEqual(b.excluded_edges,2)
        self.assertEqual(b.total_beats,5)
        self.assertAlmostEqual(b.rr['rr_prev'][1],200/360) # Q inclus dans la chronologie
        two=segment_beats(np.column_stack((x,-x)),samples,symbols,360)
        self.assertEqual(two.beats.shape,(2,252,2))

    def test_empty_annotations(self):
        b=segment_beats(np.zeros(1000),[100],['+'],360)
        self.assertEqual(b.beats.shape,(0,252))
        self.assertEqual(len(b.labels),0)

if __name__=='__main__':
    unittest.main()
