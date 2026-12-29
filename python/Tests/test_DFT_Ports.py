# -*- coding: utf-8 -*-
#
# Unit tests for time-to-frequency DFT and port probe post-processing
# (openEMS.utilities.DFT_time2freq, openEMS.ports._load_ui_file / UI_data / CalcPort).
#

import os
import tempfile
import tracemalloc
import unittest
import numpy as np

from CSXCAD import ContinuousStructure
from openEMS.utilities import DFT_time2freq
from openEMS.ports import (
    _load_ui_file, UI_data, LumpedPort, MSLPort, RectWGPort,
    CoaxialPort, StripLinePort, CPWPort,
)


def _reference_dft(t, val, freq, signal_type='pulse'):
    """Literal reference implementation matching original DFT_time2freq."""
    t = np.asarray(t)
    val = np.asarray(val)
    freq = np.asarray(freq)
    assert len(t) == len(val)
    assert len(freq) > 0
    f_val = np.zeros(len(freq)) * 1j
    for n_f in range(len(freq)):
        f_val[n_f] = np.sum(val * np.exp(-1j * 2 * np.pi * freq[n_f] * t))
    if signal_type == 'pulse':
        f_val *= t[1] - t[0]
    elif signal_type == 'periodic':
        f_val /= len(t)
    else:
        raise Exception('Unknown signal type: "{}"'.format(signal_type))
    return 2 * f_val


def _assert_dft_close(testcase, got, expected, rtol=1e-12, atol=1e-14):
    testcase.assertEqual(got.shape, expected.shape)
    testcase.assertEqual(got.dtype, np.complex128)
    scale = float(np.max(np.abs(expected))) if expected.size else 1.0
    max_err = float(np.max(np.abs(got - expected))) if expected.size else 0.0
    testcase.assertLessEqual(
        max_err, rtol * max(scale, 1e-300) + atol * max(scale, 1.0),
        msg='max_err={:.3e}, scale={:.3e}, rel={:.3e}'.format(
            max_err, scale, max_err / max(scale, 1e-300)),
    )


class Test_DFT_time2freq(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12345)

    def _damped_pulse(self, t):
        t0 = 0.25 * (t[-1] + t[0])
        tau = 0.1 * (t[-1] - t[0]) + 1e-30
        return np.exp(-((t - t0) / tau) ** 2) * np.sin(2 * np.pi * 3.2e9 * (t - t0))

    def test_uniform_time_and_freq_regimes(self):
        t = np.linspace(0.0, 2e-9, 513)
        v = self._damped_pulse(t)
        freq_grids = [
            np.linspace(1e6, 7e9, 257),
            np.linspace(0.0, 7e9, 129),
            np.linspace(7e9, 1e6, 128),          # descending
            np.linspace(-5e9, 5e9, 151),         # negative to positive
            np.array([2.4e9]),                   # single frequency
            np.linspace(1e9, 4e9, 4),            # tiny M
            np.full(64, 2.5e9),                  # df == 0
        ]
        for sig_type in ('pulse', 'periodic'):
            for freq in freq_grids:
                ref = _reference_dft(t, v, freq, signal_type=sig_type)
                got = DFT_time2freq(t, v, freq, signal_type=sig_type)
                _assert_dft_close(self, got, ref)

    def test_nonzero_t0_and_reversed_time(self):
        t_gated = np.linspace(1.5e-9, 4.5e-9, 400)
        v = self._damped_pulse(t_gated)
        for freq in (np.linspace(1e8, 8e9, 201), np.geomspace(1e8, 8e9, 201)):
            for t_use in (t_gated, t_gated[::-1]):
                ref = _reference_dft(t_use, v, freq, 'pulse')
                got = DFT_time2freq(t_use, v, freq, 'pulse')
                _assert_dft_close(self, got, ref)

    def test_ascii_rounded_timestamps_exact_taylor(self):
        # Mimic openEMS 12-digit ASCII timestamp formatting (rel jitter ~1e-12)
        t_exact = np.arange(1200, dtype=np.float64) * 4.09807315088e-11
        t_ascii = np.array([float('{:.12g}'.format(x)) for x in t_exact], dtype=np.float64)
        v = self._damped_pulse(t_ascii)
        for freq in (np.linspace(1e8, 6e9, 301), np.geomspace(1e8, 6e9, 301)):
            ref = _reference_dft(t_ascii, v, freq, 'pulse')
            got = DFT_time2freq(t_ascii, v, freq, 'pulse')
            _assert_dft_close(self, got, ref, rtol=1e-13)

    def test_large_chirp_phase_wrap_precision(self):
        # Large df * dt * max(N, M)^2 stress test for CZT range reduction
        N = 1024
        M = 512
        t = np.arange(N, dtype=np.float64) * 0.25
        v = self.rng.standard_normal(N)
        freq = np.linspace(0.13, 1.87, M)
        ref = _reference_dft(t, v, freq, 'pulse')
        got = DFT_time2freq(t, v, freq, 'pulse')
        _assert_dft_close(self, got, ref, rtol=1e-11)

    def test_arbitrary_frequencies_uniform_time(self):
        t = np.linspace(0.0, 5e-9, 600)
        v = self._damped_pulse(t)
        freq_log = np.geomspace(1e7, 1e10, 300)
        freq_rand = self.rng.uniform(-5e9, 1e10, size=250)
        freq_dups = np.concatenate([freq_log[:40], freq_log[:40][::-1]])
        for freq in (freq_log, freq_rand, freq_dups):
            ref = _reference_dft(t, v, freq, 'pulse')
            got = DFT_time2freq(t, v, freq, 'pulse')
            _assert_dft_close(self, got, ref)

    def test_nonuniform_time_uniform_and_arbitrary_freq(self):
        t_nu = np.sort(self.rng.uniform(0.0, 3e-9, size=400))
        v = self._damped_pulse(t_nu)
        for freq in (np.linspace(1e8, 8e9, 250), self.rng.uniform(1e8, 8e9, size=250)):
            ref = _reference_dft(t_nu, v, freq, 'pulse')
            got = DFT_time2freq(t_nu, v, freq, 'pulse')
            _assert_dft_close(self, got, ref)

    def test_complex_inputs_and_lists(self):
        t = list(np.linspace(0.0, 1e-9, 128))
        v = (self.rng.standard_normal(128) + 1j * self.rng.standard_normal(128))
        for freq in (list(np.linspace(1e8, 5e9, 64)), list(np.geomspace(1e8, 5e9, 64))):
            ref = _reference_dft(t, v, freq, 'periodic')
            got = DFT_time2freq(t, v, freq, 'periodic')
            _assert_dft_close(self, got, ref)
        # Complex frequencies fallback
        cfreq = np.array([1e9 + 1e7j, 2e9 - 5e6j])
        ref = _reference_dft(t, v, cfreq, 'pulse')
        got = DFT_time2freq(t, v, cfreq, 'pulse')
        _assert_dft_close(self, got, ref)

    def test_edge_cases_and_errors(self):
        t = np.linspace(0.0, 1e-9, 16)
        v = np.ones(16)
        with self.assertRaises(Exception):
            DFT_time2freq(t, v, [1e9], signal_type='unknown')
        with self.assertRaises(AssertionError):
            DFT_time2freq(t[:-1], v, [1e9])
        with self.assertRaises(AssertionError):
            DFT_time2freq(t, v, [])
        # Single-sample periodic works; single-sample pulse raises IndexError
        ref1 = _reference_dft([0.5e-9], [2.5], [1e9, 2e9], 'periodic')
        got1 = DFT_time2freq([0.5e-9], [2.5], [1e9, 2e9], 'periodic')
        _assert_dft_close(self, got1, ref1)
        with self.assertRaises(IndexError):
            DFT_time2freq([0.5e-9], [2.5], [1e9], 'pulse')
        # NaN propagation matches reference
        v_nan = v.copy()
        v_nan[3] = np.nan
        got_nan = DFT_time2freq(t, v_nan, np.linspace(1e8, 2e9, 32), 'pulse')
        self.assertTrue(np.all(np.isnan(got_nan)))

    def test_memory_bounded_for_large_transform(self):
        # An N*M dense matrix would be 16000*2000*16 = 512 MB; fast paths stay well under 32 MB
        N, M = 16000, 2000
        t = np.linspace(0.0, 1e-8, N)
        v = np.sin(2 * np.pi * 2e9 * t)
        for freq in (np.linspace(1e8, 5e9, M), np.geomspace(1e8, 5e9, M)):
            tracemalloc.start()
            try:
                out = DFT_time2freq(t, v, freq)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(out.shape, (M,))
            self.assertLess(peak, 32 * 1024 * 1024)


class Test_LoadUIFile_And_Ports(unittest.TestCase):
    def test_load_ui_file_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Standard 2-col tab-separated + CRLF
            p1 = os.path.join(tmp, 'u2')
            with open(p1, 'wb') as f:
                f.write(b'% header\r\n% t/s\tvoltage\r\n0\t-0\r\n1e-11\t2.5e-3\r\n2e-11\t-1.25e-2\r\n')
            d, cols = _load_ui_file(p1)
            self.assertEqual(cols, ['t/s', 'voltage'])
            np.testing.assert_array_equal(d, [[0.0, -0.0], [1e-11, 2.5e-3], [2e-11, -1.25e-2]])

            # 3-col mode_purity with blank lines
            p2 = os.path.join(tmp, 'u3')
            with open(p2, 'w') as f:
                f.write('% t/s\tvoltage\tmode_purity\n\n0 1.0 0.99\n\n1e-11 2.0 0.98\n\n')
            d2, cols2 = _load_ui_file(p2)
            self.assertEqual(cols2, ['t/s', 'voltage', 'mode_purity'])
            np.testing.assert_array_equal(d2, [[0.0, 1.0, 0.99], [1e-11, 2.0, 0.98]])

            # Embedded comment replacing last header line with invalid first col raises ValueError
            p2b = os.path.join(tmp, 'u3_midcomment')
            with open(p2b, 'w') as f:
                f.write('% t/s\tvoltage\n0 1.0\n% mid\n1e-11 2.0\n')
            with self.assertRaises(ValueError):
                _load_ui_file(p2b)

            # Headerless
            p3 = os.path.join(tmp, 'nohdr')
            with open(p3, 'w') as f:
                f.write('0 1.5\n1e-11 2.5\n')
            d3, cols3 = _load_ui_file(p3)
            self.assertIsNone(cols3)
            np.testing.assert_array_equal(d3, [[0.0, 1.5], [1e-11, 2.5]])

            # Empty data
            p4 = os.path.join(tmp, 'empty')
            with open(p4, 'w') as f:
                f.write('% t/s\tvoltage\n')
            d4, cols4 = _load_ui_file(p4)
            self.assertEqual(cols4, ['t/s', 'voltage'])
            self.assertEqual(d4.size, 0)

            # Bad first column raises ValueError
            p5 = os.path.join(tmp, 'badhdr')
            with open(p5, 'w') as f:
                f.write('% freq\tvoltage\n0 1\n')
            with self.assertRaises(ValueError):
                _load_ui_file(p5)

            # Malformed numeric token raises ValueError
            p6 = os.path.join(tmp, 'badnum')
            with open(p6, 'w') as f:
                f.write('% t/s\tvoltage\n0 1\nbad 2\n')
            with self.assertRaises(ValueError):
                _load_ui_file(p6)

    def test_compensating_short_and_long_rows(self):
        # The total number of entries is correct, but row boundaries matter.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'uneven')
            with open(path, 'w') as f:
                f.write('% t/s voltage\n0 1\n2\n3 4 5\n')
            with self.assertRaises(ValueError):
                _load_ui_file(path)

    def test_ui_data_and_ports_batched_exactness(self):
        t = np.linspace(0.0, 2e-9, 256)
        t_alt = np.linspace(0.0, 2e-9, 200)  # differing time vector
        freqs = [np.linspace(1e8, 5e9, 128), np.geomspace(1e8, 5e9, 128), 2.5e9]

        with tempfile.TemporaryDirectory() as tmp:
            # Write synthetic MSL, Lumped, RectWG (with mode_purity), StripLine, CPW files
            csx = ContinuousStructure()
            grid = csx.GetGrid()
            grid.SetDeltaUnit(1e-3)
            grid.SetLines('x', np.linspace(0, 100, 15))
            grid.SetLines('y', np.linspace(-8, 8, 20))
            grid.SetLines('z', np.linspace(-10, 10, 20))
            metal = csx.AddMetal('pec')

            msl = MSLPort(csx, 1, metal, [0, -2, 0], [50, 2, -2], 'x', 'z', excite=1)
            wg = RectWGPort(csx, 2, [0, -5, -5], [50, 5, 5], 'x', 10e-3, 10e-3, 'TE10', excite=0)
            sl = StripLinePort(csx, 3, metal, [0, -2, 2], [50, 2, 2], 'x', 'z', height=4, excite=0)
            cpw = CPWPort(csx, 4, metal, [0, -2, 4], [50, 2, 4], 'x', 'y', gap_width=1, excite=0)
            coax = CoaxialPort(csx, 5, metal, None, [0, 0, -4], [50, 0, -4], 'x', 1, 3, 4, excite=0)
            lmp = LumpedPort(csx, 6, 50.0, [10, 0, -1], [10, 0, 1], 'z', excite=0)

            all_ports = [msl, wg, sl, cpw, coax, lmp]
            rng = np.random.default_rng(7)
            signals = {}
            for p in all_ports:
                for idx, fn in enumerate(p.U_filenames + p.I_filenames):
                    sig = np.exp(-((t - 0.5e-9) / 0.2e-9) ** 2) * (
                        0.5 + np.sin(2 * np.pi * (1.2e9 + 0.1e9 * idx) * t) + 0.05 * rng.standard_normal(len(t))
                    )
                    signals[fn] = sig
                    fpath = os.path.join(tmp, fn)
                    if p is wg:
                        purity = np.full_like(t, 0.995)
                        np.savetxt(fpath, np.column_stack([t, sig, purity]),
                                   header='t/s\tvoltage\tmode_purity', comments='% ')
                    else:
                        np.savetxt(fpath, np.column_stack([t, sig]),
                                   header='t/s\tvoltage', comments='% ')

            # Check each port type against reference DFT
            for f in freqs:
                f_arr = np.atleast_1d(f)
                msl.CalcPort(tmp, f, ref_impedance=50.0, ref_plane_shift=10.0)
                ref_u1 = _reference_dft(t, signals[msl.U_filenames[1]], f_arr)
                _assert_dft_close(self, msl.u_data.ui_f_val[1], ref_u1)
                np.testing.assert_array_equal(msl.u_time, t)
                np.testing.assert_array_equal(msl.ut_tot, signals[msl.U_filenames[1]])

                wg_f = np.linspace(20e9, 26e9, 128) if not np.isscalar(f) else 22e9
                wg.CalcPort(tmp, wg_f)
                self.assertIsNotNone(wg.u_mode_purity[0])
                np.testing.assert_allclose(wg.u_mode_purity[0], 0.995)

                for p in (sl, cpw, coax, lmp):
                    p.CalcPort(tmp, f, ref_impedance=50.0)
                    self.assertEqual(len(p.uf_inc), len(f_arr))
                    self.assertTrue(np.all(np.isfinite(p.P_inc)))

            # Check UI_data when files have mismatched time vectors
            p_alt = os.path.join(tmp, 'alt_probe')
            sig_alt = np.sin(2 * np.pi * 2e9 * t_alt)
            np.savetxt(p_alt, np.column_stack([t_alt, sig_alt]),
                       header='t/s\tvoltage', comments='% ')
            ui = UI_data([lmp.U_filenames[0], 'alt_probe'], tmp, freqs[0])
            _assert_dft_close(self, ui.ui_f_val[0], _reference_dft(t, signals[lmp.U_filenames[0]], freqs[0]))
            _assert_dft_close(self, ui.ui_f_val[1], _reference_dft(t_alt, sig_alt, freqs[0]))


if __name__ == '__main__':
    unittest.main()
