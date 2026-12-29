# -*- coding: utf-8 -*-
#
# Copyright (C) 2015,20016 Thorsten Liebig (Thorsten.Liebig@gmx.de)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#

import os

import numpy as np
import h5py

from CSXCAD.Utilities import CheckNyDir
from openEMS.physical_constants import C0

def _next_smooth_len(n):
    """Choose a 5-smooth integer >= n (fast radix-2/3/5 length for PocketFFT)."""
    if n <= 16:
        return 1 << (n - 1).bit_length()
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            rem = (n + p35 - 1) // p35
            p2 = 1 << (rem - 1).bit_length() if rem > 1 else 1
            cand = p35 * p2
            if cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    return best


def _mod2_prod(a, b):
    """Compute (a * b) mod 2 with extended (~105-bit) intermediate precision.

    Uses a Veltkamp split (C = 2**27 + 1) so phase arguments such as
    df * dt * m**2 or 2 * f0 * dt * n retain full float64 precision even when
    |a * b| is large.
    """
    a = float(a)
    if a == 0.0:
        return np.zeros_like(b, dtype=np.float64)
    C = 134217729.0  # 2**27 + 1
    a_c = C * a
    a_hi = a_c - (a_c - a)
    a_lo = a - a_hi

    b_c = C * b
    b_hi = b_c - (b_c - b)
    b_lo = b - b_hi

    p1 = np.remainder(a_hi * b_hi, 2.0)
    p2 = np.remainder(a_hi * b_lo, 2.0)
    p3 = np.remainder(a_lo * b_hi, 2.0)
    p4 = np.remainder(a_lo * b_lo, 2.0)
    return np.remainder(p1 + p2 + p3 + p4, 2.0)


def _binary_powers_ri(phase_step, count, out_re=None, out_im=None):
    """Compute cos(r * phase_step), sin(r * phase_step) for r = 0..count-1.

    Uses binary-tree doubling with direct trig anchors at every power of
    two (only ceil(log2(count)) trig evaluations per frequency, O(log count)
    rounding depth and zero linear drift).
    """
    M = len(phase_step)
    if out_re is None:
        out_re = np.empty((count, M), dtype=np.float64)
    if out_im is None:
        out_im = np.empty((count, M), dtype=np.float64)
    out_re[0] = 1.0
    out_im[0] = 0.0
    filled = 1
    while filled < count:
        step = min(filled, count - filled)
        ang = filled * phase_step
        wr = np.cos(ang)
        wi = np.sin(ang)
        r0 = out_re[:step]
        i0 = out_im[:step]
        out_re[filled:filled + step] = r0 * wr - i0 * wi
        out_im[filled:filled + step] = r0 * wi + i0 * wr
        filled += step
    return out_re, out_im


def _czt_uniform(vals_2d, t0, dt, f0, df, M):
    """Exact Bluestein Chirp Z-Transform for uniform t and uniform freq.

    Evaluates sum_{n=0}^{N-1} vals_2d[k, n] * exp(-2j*pi*(f0+m*df)*(t0+n*dt))
    in O((N + M) log(N + M)) time and O(N + M) working memory.
    """
    K, N = vals_2d.shape
    L = _next_smooth_len(N + M - 1)
    alpha = df * dt
    max_nm = max(N, M)

    # Single shared chirp evaluation: chirp_pos[m] = exp(+i * pi * alpha * m^2)
    m_idx = np.arange(max_nm, dtype=np.float64)
    m2 = m_idx * m_idx
    chirp_phase = _mod2_prod(alpha, m2) * np.pi
    chirp_pos = np.cos(chirp_phase) + 1j * np.sin(chirp_phase)
    chirp_neg = chirp_pos.conj()

    # Pre-chirp: exp(-i * 2*pi * f0 * dt * n - i * pi * alpha * n^2)
    if f0 != 0.0:
        f0_phase = _mod2_prod(2.0 * f0 * dt, m_idx[:N]) * (-np.pi)
        pre_chirp = (np.cos(f0_phase) + 1j * np.sin(f0_phase)) * chirp_neg[:N]
    else:
        pre_chirp = chirp_neg[:N]

    # Convolution kernel wrapped into length L
    h = np.zeros(L, dtype=np.complex128)
    h[:M] = chirp_pos[:M]
    if N > 1:
        h[L - (N - 1):] = chirp_pos[N - 1:0:-1]
    H_fft = np.fft.fft(h)

    # Post-chirp: exp(-i * 2*pi * (f0 + k*df) * t0 - i * pi * alpha * k^2)
    if t0 != 0.0:
        t0_lin = np.remainder(2.0 * f0 * t0, 2.0) + _mod2_prod(2.0 * df * t0, m_idx[:M])
        t0_phase = np.remainder(t0_lin, 2.0) * (-np.pi)
        post_chirp = (np.cos(t0_phase) + 1j * np.sin(t0_phase)) * chirp_neg[:M]
    else:
        post_chirp = chirp_neg[:M]

    # Chunk along K to cap temporary FFT buffer at ~16 MiB
    k_chunk = max(1, (16 * 1024 * 1024) // max(1, L * 16))
    out = np.empty((K, M), dtype=np.complex128)
    for k0 in range(0, K, k_chunk):
        k1 = min(K, k0 + k_chunk)
        a_fft = np.fft.fft(vals_2d[k0:k1] * pre_chirp, n=L, axis=-1)
        a_fft *= H_fft
        conv = np.fft.ifft(a_fft, axis=-1)[:, :M]
        conv *= post_chirp
        out[k0:k1] = conv
    return out


def _bsgs_uniform_t(vals_2d, t0, dt, freq):
    """Exact 2D Baby-Step/Giant-Step GEMM for uniform t and arbitrary freq.

    Factors n = q*Q + r so exp(-2j*pi*f*(q*Q+r)*dt) = w^(q*Q) * w^r,
    evaluating the inner sum with real BLAS DGEMM (or ZGEMM for complex vals)
    and tiling frequencies so temporary working memory stays <= ~12 MiB.
    """
    K, N = vals_2d.shape
    M = len(freq)
    is_real = not np.iscomplexobj(vals_2d)

    # Choose Q to balance O(Q*M) power generation vs O(K*(N/Q)*M) reduction
    Q = int(round(np.sqrt(N * max(K, 1) * 1.5) / 16.0)) * 16
    Q = max(32, min(Q, N, 512))
    P = (N + Q - 1) // Q
    N_pad = P * Q

    if N_pad == N:
        V = np.ascontiguousarray(vals_2d).reshape(K * P, Q)
    else:
        V = np.zeros((K, N_pad), dtype=vals_2d.dtype)
        V[:, :N] = vals_2d
        V = V.reshape(K * P, Q)

    # Cap working set (B_ri + Y_ri) to ~8 MiB
    row_bytes = (Q + K * P) * 16
    M_tile = max(64, min(M, 512, (8 * 1024 * 1024) // max(1, row_bytes)))

    out = np.empty((K, M), dtype=np.complex128)
    two_pi_dt = -2.0 * np.pi * dt

    for m0 in range(0, M, M_tile):
        m1 = min(M, m0 + M_tile)
        f_blk = freq[m0:m1]
        mb = m1 - m0
        step_r = f_blk * two_pi_dt
        A_re, A_im = _binary_powers_ri(step_r * Q, P)

        if is_real:
            B_ri = np.empty((Q, 2 * mb), dtype=np.float64)
            _binary_powers_ri(step_r, Q, out_re=B_ri[:, :mb], out_im=B_ri[:, mb:])
            Y_ri = (V @ B_ri).reshape(K, P, 2 * mb)
            Y_re = Y_ri[:, :, :mb]
            Y_im = Y_ri[:, :, mb:]
            re = np.sum(Y_re * A_re, axis=1) - np.sum(Y_im * A_im, axis=1)
            im = np.sum(Y_re * A_im, axis=1) + np.sum(Y_im * A_re, axis=1)
            blk = re + 1j * im
        else:
            B_re, B_im = _binary_powers_ri(step_r, Q)
            Y = (V @ (B_re + 1j * B_im)).reshape(K, P, mb)
            blk = np.sum(Y * (A_re + 1j * A_im), axis=1)

        if t0 != 0.0:
            ph0 = (-2.0 * np.pi * t0) * f_blk
            blk *= (np.cos(ph0) + 1j * np.sin(ph0))
        out[:, m0:m1] = blk
    return out


def _bsgs_uniform_freq(vals_2d, t, f0, df, M):
    """Exact 2D Baby-Step/Giant-Step GEMM for arbitrary t and uniform freq."""
    K, N = vals_2d.shape
    Q = int(round(np.sqrt(M) / 16.0)) * 16
    Q = max(32, min(Q, M, 256))
    P = (M + Q - 1) // Q
    N_tile = 256

    out_2d = np.zeros((K, P, Q), dtype=np.complex128)
    two_pi_df = -2.0 * np.pi * df

    for n0 in range(0, N, N_tile):
        n1 = min(N, n0 + N_tile)
        t_blk = t[n0:n1]
        v_blk = vals_2d[:, n0:n1]
        step = two_pi_df * t_blk
        H_re, H_im = _binary_powers_ri(step, Q)
        G_re, G_im = _binary_powers_ri(step * Q, P)
        H_T = (H_re + 1j * H_im).T  # (nb, Q)
        G = G_re + 1j * G_im        # (P, nb)
        if f0 != 0.0:
            ph0 = (-2.0 * np.pi * f0) * t_blk
            u_blk = v_blk * (np.cos(ph0) + 1j * np.sin(ph0))
        else:
            u_blk = v_blk
        for b in range(K):
            out_2d[b] += (G * u_blk[b]) @ H_T
    return out_2d.reshape(K, P * Q)[:, :M]


def _dft_tiled_arbitrary(vals_2d, t, freq):
    """Memory-bounded exact tiled DFT for arbitrary t and arbitrary freq."""
    K, N = vals_2d.shape
    M = len(freq)
    is_real = (not np.iscomplexobj(vals_2d)) and (not np.iscomplexobj(freq))
    N_tile = 256
    M_tile = 256
    out = np.zeros((K, M), dtype=np.complex128)
    two_pi = -2.0 * np.pi

    for m0 in range(0, M, M_tile):
        m1 = min(M, m0 + M_tile)
        f_blk = freq[m0:m1]
        acc = np.zeros((K, m1 - m0), dtype=np.complex128)
        for n0 in range(0, N, N_tile):
            n1 = min(N, n0 + N_tile)
            t_blk = t[n0:n1]
            v_blk = vals_2d[:, n0:n1]
            if is_real:
                theta = np.outer(f_blk, t_blk)
                theta *= two_pi
                acc.real += v_blk @ np.cos(theta).T
                acc.imag += v_blk @ np.sin(theta).T
            else:
                acc += v_blk @ np.exp((two_pi * 1j) * np.outer(t_blk, f_blk))
        out[:, m0:m1] = acc
    return out


def _dft_time2freq_batch(t, vals, freq, signal_type='pulse'):
    """Batched time-to-frequency DFT for signals sharing `t` and `freq`.

    The accelerated paths change floating-point summation order. Nearly
    regular grids also use small phase corrections for rounded samples.

    Parameters
    ----------
    t : 1D array-like of length N
    vals : 2D array-like of shape (K, N)
    freq : 1D array-like of length M
    signal_type : 'pulse' or 'periodic'

    Returns
    -------
    ndarray of shape (K, M), dtype complex128
    """
    t_arr = np.asarray(t, dtype=np.float64)
    vals_arr = np.asarray(vals)
    if np.iscomplexobj(vals_arr):
        vals_2d = np.asarray(vals_arr, dtype=np.complex128)
    else:
        vals_2d = np.asarray(vals_arr, dtype=np.float64)
    if vals_2d.ndim != 2:
        raise ValueError('vals must be 2D of shape (K, N)')

    K, N = vals_2d.shape
    assert len(t_arr) == N
    freq_raw = np.asarray(freq)
    M = len(freq_raw)
    assert M > 0

    if signal_type == 'pulse':
        norm = t_arr[1] - t_arr[0]
    elif signal_type == 'periodic':
        norm = 1.0 / N if N > 0 else np.nan
    else:
        raise Exception('Unknown signal type: "{}"'.format(signal_type))

    if N == 0:
        f_val = np.zeros((K, M), dtype=np.complex128)
        f_val /= N  # matches original 0/0 -> nan+nanj for periodic
        return 2.0 * f_val

    freq_complex = np.iscomplexobj(freq_raw)
    freq_arr = np.asarray(freq_raw, dtype=np.complex128 if freq_complex else np.float64)

    # Fast direct path for tiny frequency counts (M <= 4): evaluates each
    # frequency identically whether M == 1 or M in {2, 3, 4}, preserving
    # bit-for-bit consistency between scalar and short-vector frequency calls.
    if M <= 4 and not freq_complex:
        res = np.empty((K, M), dtype=np.complex128)
        is_real = not np.iscomplexobj(vals_2d)
        for m in range(M):
            theta = (-2.0 * np.pi * freq_arr[m]) * t_arr
            if is_real:
                res[:, m] = (vals_2d @ np.cos(theta)) + 1j * (vals_2d @ np.sin(theta))
            else:
                res[:, m] = vals_2d @ (np.cos(theta) + 1j * np.sin(theta))
        return res * (2.0 * norm)

    # Exact fallback for non-finite inputs or complex frequencies
    if freq_complex or not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(freq_arr))
                            and np.all(np.isfinite(vals_2d))):
        f_val = np.zeros((K, M), dtype=np.complex128)
        for n_f in range(M):
            w = np.exp(-1j * 2.0 * np.pi * freq_arr[n_f] * t_arr)
            for b in range(K):
                f_val[b, n_f] = np.sum(vals_2d[b] * w)
        return (2.0 * norm) * f_val

    if N == 1:
        w = np.exp((-2j * np.pi * t_arr[0]) * freq_arr)
        res = vals_2d[:, 0:1] * w[None, :]
        return res * (2.0 * norm)

    if N * M <= 4096:
        theta = (-2.0 * np.pi) * np.outer(freq_arr, t_arr)
        if not np.iscomplexobj(vals_2d):
            res = (vals_2d @ np.cos(theta).T) + 1j * (vals_2d @ np.sin(theta).T)
        else:
            res = vals_2d @ (np.cos(theta) + 1j * np.sin(theta)).T
        return res * (2.0 * norm)

    # Check if time samples are uniform or near-uniform (e.g. openEMS ASCII probes)
    t0 = float(t_arr[0])
    dt_fit = float(t_arr[-1] - t0) / (N - 1)
    dt_err = t_arr - (t0 + np.arange(N, dtype=np.float64) * dt_fit)
    max_dt_err = float(np.max(np.abs(dt_err)))
    f_max = float(np.max(np.abs(freq_arr)))
    phi_max = 2.0 * np.pi * f_max * max_dt_err

    # For orders 1 to 3, bound the Taylor remainder |phi|^(p+1)/(p+1)! by 1e-16.
    if phi_max <= 1e-15:
        t_order = 0
    elif phi_max <= 1.4e-8:
        t_order = 1
    elif phi_max <= 8.4e-6:
        t_order = 2
    elif phi_max <= 2.2e-4:
        t_order = 3
    else:
        t_order = -1

    # Check if frequencies are uniform or near-uniform (e.g. np.linspace)
    f0 = float(freq_arr[0])
    df_fit = float(freq_arr[-1] - f0) / (M - 1)
    df_err = freq_arr - (f0 + np.arange(M, dtype=np.float64) * df_fit)
    t_max = float(np.max(np.abs(t_arr)))
    psi_max = 2.0 * np.pi * t_max * float(np.max(np.abs(df_err)))

    if t_order >= 0:
        can_czt = (
            M >= 16 and N >= 16
            and abs(df_fit) > 0.0
            and max(N, M) < 50_000_000
            and abs(df_fit * dt_fit) < 1e290
            and abs(f0 * dt_fit) < 1e290
            and abs(df_fit * t0) < 1e290
            and (psi_max <= 1e-14 or (psi_max <= 1.4e-8 and t_order <= 1))
        )

        f_order = 1 if (can_czt and psi_max > 1e-14) else 0

        if t_order == 0 and f_order == 0:
            work = vals_2d
        else:
            blocks = [vals_2d]
            if t_order >= 1:
                dt_pow = dt_err
                fact = 1.0
                for p in range(1, t_order + 1):
                    fact *= p
                    blocks.append(vals_2d * (dt_pow / fact))
                    if p < t_order:
                        dt_pow = dt_pow * dt_err
            if f_order == 1:
                blocks.append(vals_2d * t_arr)
            work = np.vstack(blocks)

        if can_czt:
            res_all = _czt_uniform(work, t0, dt_fit, f0, df_fit, M)
        else:
            res_all = _bsgs_uniform_t(work, t0, dt_fit, freq_arr)

        if t_order == 0 and f_order == 0:
            res = res_all
        else:
            res = res_all[:K].copy()
            if t_order >= 1:
                w = (-2j * np.pi) * freq_arr
                w_pow = w
                for p in range(1, t_order + 1):
                    res += res_all[p * K:(p + 1) * K] * w_pow
                    if p < t_order:
                        w_pow = w_pow * w
            if f_order == 1:
                idx_f = (t_order + 1) * K
                res += res_all[idx_f:idx_f + K] * ((-2j * np.pi) * df_err)
        return res * (2.0 * norm)

    # Non-uniform t with uniform freq: dual 2D Baby-Step/Giant-Step
    if M >= 32 and psi_max <= 1e-14 and abs(df_fit) > 0.0:
        res = _bsgs_uniform_freq(vals_2d, t_arr, f0, df_fit, M)
        return res * (2.0 * norm)

    # General non-uniform t and non-uniform freq: memory-bounded tiled GEMM
    res = _dft_tiled_arbitrary(vals_2d, t_arr, freq_arr)
    return res * (2.0 * norm)


def DFT_time2freq( t, val, freq, signal_type='pulse'):
    assert len(t)==len(val)
    assert len(freq)>0
    val_arr = np.asarray(val)
    return _dft_time2freq_batch(t, val_arr[None, :], freq, signal_type=signal_type)[0]

def Check_Array_Equal(a,b, tol, relative=False):
    a = np.array(a)
    b = np.array(b)
    if a.shape!=b.shape:
        return False
    if tol==0:
        return (a==b).all()
    if relative:
        d = np.abs((a-b)/a)
    else:
        d = np.abs((a-b))
    return np.max(d)<tol

def DelayFidelity(nf2ff, port, sim_path, weight_theta, weight_phi, theta, phi,
                  f_0, f_c, center=[0, 0, 0], radius=1, read_cached=False,
                  verbose=0):
    """Time delay from the source port to the antenna phase centre, and fidelity.

    The fidelity is the similarity between the excitation pulse and the radiated
    pulse, as a normalised scalar product. With Gaussian excitation the delay
    resolution is at or below ``((f_0+f_c)*OverSampling)**-1``, where
    `OverSampling` is the :class:`openEMS.openEMS` parameter.

    `weight_theta` and `weight_phi` weight the two far-field components and may
    be complex, so any polarisation can be examined: ``(sin(t), cos(t))`` for a
    linear tilt of `t`, ``(-1j, 1)`` for right hand circular.

    :param nf2ff: the box returned by `CreateNF2FFBox`
    :param port: the port the antenna is fed from
    :param sim_path: str -- path of the simulation results
    :param weight_theta/weight_phi: complex -- weights of E_theta / E_phi
    :param theta/phi: array like -- angles to evaluate, in degrees
    :param f_0: float -- center frequency of `SetGaussExcite`
    :param f_c: float -- cutoff frequency of `SetGaussExcite`
    :param center: (3,) array -- phase center, forwarded to `CalcNF2FF`
    :param radius: float -- radius, forwarded to `CalcNF2FF`
    :returns: (delay, fidelity, nf2ff_results) -- delay in s and fidelity in
              0..1, both with theta along the rows and phi along the columns

    See Also
    --------
    openEMS.nf2ff.nf2ff.CalcNF2FF
    """
    # deferred: openEMS.ports imports this module
    from openEMS.ports import _load_ui_file
    ut, _ = _load_ui_file(os.path.join(sim_path, port.U_filenames[0]))
    it, _ = _load_ui_file(os.path.join(sim_path, port.I_filenames[0]))
    dt = ut[1, 0] - ut[0, 0]

    fftsize = 2**(int(np.ceil(np.log2(ut.shape[0]))) + 1)
    df      = 1.0/(dt*fftsize)
    uport   = np.fft.fft(ut[:, 1], fftsize)[:fftsize//2+1]
    iport   = np.fft.fft(it[:, 1], fftsize)[:fftsize//2+1]
    fport   = df*np.arange(fftsize//2 + 1)

    f_ind = np.where((fport > f_0 - f_c) & (fport < f_0 + f_c))[0]
    if len(f_ind) == 0:
        raise Exception('DelayFidelity: no frequency samples inside f_0 +/- f_c')
    if verbose:
        print('DelayFidelity: {} frequencies'.format(len(f_ind)))

    # the feed resistance is named R on a lumped port and feed_R on a
    # transmission line port
    feed_R = getattr(port, 'feed_R', None)
    if feed_R is None:
        feed_R = getattr(port, 'R', None)
    if feed_R is None or not np.isfinite(feed_R):
        raise Exception('DelayFidelity: the port has no finite feed resistance')

    # excitation in the frequency domain, kept only inside the band
    exc_f        = uport + iport*feed_R
    band         = np.zeros_like(exc_f)
    band[f_ind]  = exc_f[f_ind]
    exc_f        = band/np.sqrt(np.sum(np.abs(band)**2))

    res = nf2ff.CalcNF2FF(sim_path, fport[f_ind], theta, phi, radius=radius,
                          center=center, read_cached=read_cached, verbose=verbose)

    # (theta, phi, frequency)
    radfield = np.stack([weight_theta*res.E_theta[n] + weight_phi*res.E_phi[n]
                         for n in range(len(res.freq))], axis=2)
    # undo the propagation delay over the far-field radius
    correction = np.exp(-2j*np.pi*res.r/C0*np.asarray(res.freq)).reshape(1, 1, -1)
    radfield  = radfield/correction
    radfield  = radfield/np.sqrt(np.sum(np.abs(radfield)**2, axis=2))[:, :, None]

    rad_f = np.zeros((len(res.theta), len(res.phi), len(fport)), dtype=complex)
    rad_f[:, :, f_ind] = radfield

    # cross correlation, evaluated in the time domain as an analytic signal
    cr_f = rad_f*np.conj(exc_f).reshape(1, 1, -1)
    cr   = np.fft.ifft(cr_f[:, :, :-1], axis=2)*(len(fport) - 1)

    fidelity  = np.max(np.abs(cr), axis=2)
    delay_ind = np.argmax(np.abs(cr), axis=2)
    # double the time step: the spectrum above was single sided
    delay     = delay_ind*dt*2

    if verbose:
        print('DelayFidelity: delay resolution = {:g} ns'.format(dt*2e9))
    return delay, fidelity, res


def check_mode_purity(label, signal, purity, threshold=0.99, sig_frac=0.01):
    """Assert mode purity > threshold where the signal exceeds sig_frac * peak.

    Parameters
    ----------
    label : str
        Descriptive name used in the assertion message.
    signal : array
        Time-domain signal amplitude (column 1 of probe file).
    purity : array or None
        Mode purity time series (column 2 of probe file), or None if unavailable.
    threshold : float
        Minimum acceptable mode purity (default 0.99 = 99 %).
    sig_frac : float
        Ignore time steps where ``|signal| < sig_frac * max(|signal|)``.

    Notes
    -----
    Purity can be negative when the wave travels in the opposite direction
    (e.g. the receive port seeing the transmitted wave), so abs(purity) is used.
    """
    if purity is None:
        return
    mask = np.abs(signal) >= sig_frac * np.max(np.abs(signal))
    if not np.any(mask):
        return
    min_purity = np.min(np.abs(purity[mask]))
    print('{}: min mode purity = {:.1f}% ({:.1f}% of samples considered)'.format(
        label, 100*min_purity, 100*np.sum(mask)/len(signal)))
    assert min_purity >= threshold, \
        '{}: mode purity {:.1f}% below {:.0f}% threshold'.format(
            label, 100*min_purity, 100*threshold)


class HDF5Dump:
    """Reader for an openEMS HDF5 field dump file.

    Opens the file, reads the (cheap) metadata up front and keeps the file
    open for subsequent field reads.  All metadata -- the dump type, whether
    the file holds time or frequency domain data, the number of samples and
    the mesh size -- is available *before* any field data is read.

    The region of interest is configured on the object and then applies to
    every field access.  `SetPlane`, `SetRange` and `SetSampling` restrict
    the read to a plane, a sub-range or a sub-sampled grid; the selection is
    passed down to HDF5 so that only the requested data is read from disk.
    Field data is always returned in the natural, x-inner order
    ``(3, Nx, Ny, Nz)`` regardless of how the file is stored on disk.

    Parameters
    ----------
    filename : str or h5py.File
        Path to the dump file, or an already open file.  An already open file
        is *not* closed by this class.

    Examples
    --------
    >>> with HDF5Dump('Ef.h5') as dump:
    ...     print(dump)
    ...     dump.SetPlane('z', pos=10e-3)          # nearest z-line to 10 mm
    ...     dump.SetSampling(2, 2, 1)              # every other x and y line
    ...     for freq, field in dump.IterFD():
    ...         pass

    A time domain dump can be evaluated at a frequency directly; the DFT is
    then done on the fly, holding only one timestep in memory at a time:

    >>> with HDF5Dump('Et.h5') as dump:
    ...     E = dump.GetFieldAtFrequency(2.4e9)

    See Also
    --------
    openEMS.sar_utils.readSAR : convenience reader for SAR result files
    """

    #: Relative tolerance when matching a frequency requested from
    #: `GetFieldAtFrequency` against the frequencies stored in the file.
    FREQ_RTOL = 1e-6

    # names of the /Mesh datasets, keyed by the mesh_type attribute;
    # mirrors the openEMS HDF5 writer (tools/hdf5_file_writer.cpp)
    _MESH_NAMES = {0: ('x', 'y', 'z'),            # Cartesian
                   1: ('rho', 'alpha', 'z'),      # cylindrical
                   2: ('r', 'theta', 'phi')}      # spherical (NF2FF)

    # dump_type attribute --> human readable name
    _DUMP_TYPE_NAMES = {  0: 'E-field (TD)',      10: 'E-field (FD)',
                          1: 'H-field (TD)',      11: 'H-field (FD)',
                          2: 'J-field (TD)',      12: 'J-field (FD)',
                          3: 'rot(H)-field (TD)', 13: 'rot(H)-field (FD)',
                          4: 'D-field (TD)',      14: 'D-field (FD)',
                          5: 'B-field (TD)',      15: 'B-field (FD)',
                         20: 'local SAR',         21: '1g averaged SAR',
                         22: '10g averaged SAR',  29: 'raw SAR data'}

    def __init__(self, filename):
        self._owns_file = not isinstance(filename, h5py.File)
        #: the open `h5py.File`, for anything not wrapped here (e.g. the
        #: ``/CellData`` and ``/CellWidth`` groups of a raw SAR dump)
        self.file = h5py.File(filename, 'r') if self._owns_file else filename
        try:
            self._Init()
        except Exception:
            if self._owns_file:
                self.file.close()
            raise

    ###########################################################################
    # setup / teardown
    ###########################################################################

    def _Init(self):
        h5 = self.file
        self._root_attrs = dict(h5.attrs)

        if 'Mesh' not in h5:
            raise KeyError('"{}" does not contain a /Mesh group, this does not '
                           'look like an openEMS HDF5 dump'.format(h5.filename))
        self._mesh = self._ReadMesh()

        self._td_names = sorted(h5['FieldData/TD'].keys()) if 'FieldData/TD' in h5 else []
        self._fd_indices = self._ScanFDIndices()
        if not self._td_names and not self._fd_indices:
            raise KeyError('"{}" does not contain any /FieldData/TD or '
                           '/FieldData/FD data'.format(h5.filename))

        #: the frequencies stored in the file, in Hz (empty for a TD-only dump)
        self.frequencies = self._ReadFrequencies()
        #: grid size (Nx, Ny, Nz) of the full dump, in logical axis order
        self._legacy, self.shape, self._is_vector = self._ProbeLayout()

        #: the openEMS dump type as an integer, or None if not stored
        self.dump_type = (int(np.asarray(self._root_attrs['dump_type']).flatten()[0])
                          if 'dump_type' in self._root_attrs else None)

        self.ResetRegion()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.Close()
        return False

    def Close(self):
        """Close the file, unless it was handed in already open."""
        if self._owns_file and self.file:
            self.file.close()
        self.file = None

    def __repr__(self):
        if self.file is None:
            return '<HDF5Dump (closed)>'
        domain = []
        if self._td_names:
            domain.append('{} timesteps'.format(len(self._td_names)))
        if self._fd_indices:
            domain.append('{} frequencies'.format(len(self._fd_indices)))
        region = 'full' if self._region == [None]*3 else str(self._region)
        if self._sampling != [1, 1, 1]:
            region += ', sampling {}'.format(tuple(self._sampling))
        return '<HDF5Dump {!r}: {}, {}, shape {}, region {}>'.format(
            self.file.filename, self.GetDumpTypeName(), ', '.join(domain),
            self.shape, region)

    ###########################################################################
    # metadata gathered at open time
    ###########################################################################

    def _ReadMesh(self):
        grp = self.file['Mesh']
        attrs = dict(grp.attrs)
        m_type = int(attrs.get('mesh_type', 0))
        names = self._MESH_NAMES.get(m_type, self._MESH_NAMES[0])
        if not all(n in grp for n in names):
            # no (or a wrong) mesh_type attribute: identify by the datasets present
            for t, cand in self._MESH_NAMES.items():
                if all(n in grp for n in cand):
                    m_type, names = t, cand
                    break
            else:
                raise KeyError('"{}" does not contain a valid /Mesh group'.format(self.file.filename))
        return {'lines': [np.array(grp[n]) for n in names],
                'names': list(names), 'type': m_type,
                'scaling': float(attrs.get('mesh_scaling', 1.0))}

    def _ScanFDIndices(self):
        """Collect the numeric indices of the f<n> datasets present."""
        if 'FieldData/FD' not in self.file:
            return []
        found = set()
        for key in self.file['FieldData/FD'].keys():
            if not key.startswith('f'):
                continue
            stem = key[1:]
            for suffix in ('_real', '_imag'):
                if stem.endswith(suffix):
                    stem = stem[:-len(suffix)]
                    break
            if stem.isdigit():
                found.add(int(stem))
        return sorted(found)

    def _ReadFrequencies(self):
        if not self._fd_indices:
            return np.array([])
        grp = self.file['FieldData/FD']
        if 'frequency' in grp.attrs:
            return np.atleast_1d(np.array(grp.attrs['frequency'], dtype=float))
        # fall back to the per-dataset attribute
        freqs = []
        for n in self._fd_indices:
            ds = self._FDDataset(grp, n)
            freqs.append(float(np.asarray(ds.attrs['frequency']).flatten()[0])
                         if 'frequency' in ds.attrs else np.nan)
        return np.array(freqs)

    def _ProbeLayout(self):
        """Determine axis order, logical grid shape and vector/scalar layout."""
        if self._fd_indices:
            ds = self._FDDataset(self.file['FieldData/FD'], self._fd_indices[0])
        else:
            ds = self.file['FieldData/TD'][self._td_names[0]]
        # the d_order attribute is authoritative where present, otherwise the
        # file version decides (mirrors the C++ reader): no version or <= 0.2
        # is always legacy, above that the legacy_fmt attribute says so
        if 'd_order' in ds.attrs:
            legacy = self._DecodeStr(ds.attrs['d_order']).upper() in ('NZYX', 'ZYX')
        elif float(self._root_attrs.get('openEMS_HDF5_version', 0.0)) <= 0.2:
            legacy = True
        else:
            legacy = bool(self._root_attrs.get('legacy_fmt', False))

        # len(shape) instead of Dataset.ndim: the latter is missing in the
        # ancient h5py of the oldest supported distributions
        is_vector = len(ds.shape) == 4
        shape = tuple(ds.shape[1:] if is_vector else ds.shape)
        if legacy:                    # stored (Nz,Ny,Nx) --> logical (Nx,Ny,Nz)
            shape = shape[::-1]
        return legacy, shape, is_vector

    @staticmethod
    def _DecodeStr(val):
        """Decode an HDF5 string attribute (str, bytes or 1-element array)."""
        val = np.asarray(val).flatten()
        if len(val) == 0:
            return ''
        val = val[0]
        if isinstance(val, bytes):
            return val.decode('utf-8', 'replace')
        return str(val)

    @staticmethod
    def _FDDataset(grp, n):
        """Return the dataset holding frequency index *n* (compound or legacy)."""
        for name in ('f{}'.format(n), 'f{}_real'.format(n)):
            if name in grp:
                return grp[name]
        raise KeyError('no dataset for frequency index {}'.format(n))

    ###########################################################################
    # public metadata
    ###########################################################################

    def GetDumpTypeName(self):
        """Human readable name of the dump type."""
        return self._DUMP_TYPE_NAMES.get(self.dump_type, 'unknown dump type')

    def IsTD(self):
        """True if the file holds time domain data."""
        return len(self._td_names) > 0

    def IsFD(self):
        """True if the file holds frequency domain data."""
        return len(self._fd_indices) > 0

    def IsVector(self):
        """True for a vector field dump, False for a scalar one (e.g. SAR)."""
        return self._is_vector

    def GetNumTimesteps(self):
        """Number of recorded timesteps (0 for an FD-only dump)."""
        return len(self._td_names)

    def GetNumFrequencies(self):
        """Number of recorded frequencies (0 for a TD-only dump)."""
        return len(self._fd_indices)

    def GetTimes(self):
        """The simulation times of the recorded timesteps, in s."""
        if not self.IsTD():
            return np.array([])
        grp = self.file['FieldData/TD']
        return np.array([self._TimeOf(grp, n) for n in self._td_names])

    @staticmethod
    def _TimeOf(grp, name):
        ds = grp[name]
        if 'time' not in ds.attrs:
            return np.nan
        return float(np.asarray(ds.attrs['time']).flatten()[0])

    ###########################################################################
    # region of interest
    ###########################################################################

    def _CheckDir(self, ny):
        """Resolve a direction to 0/1/2, accepting the mesh coordinate names."""
        if isinstance(ny, str):
            names = [n.lower() for n in self._mesh['names']]
            if ny.lower() in names:
                return names.index(ny.lower())
        try:
            return CheckNyDir(ny)
        except (ValueError, AssertionError):
            raise ValueError('Invalid direction `{}`, valid directions are '
                             '0/1/2 or {}'.format(ny, tuple(self._mesh['names'])))

    def ResetRegion(self, ny=None):
        """Drop plane/range/sampling settings and read the full dump again.

        Parameters
        ----------
        ny : int or str, optional
            Reset only this direction, given as 0/1/2 or a coordinate name.
            By default all three directions are reset.
        """
        # per direction the region is one of:
        #   None           -- the full extent
        #   int            -- collapsed to a single line (a plane or line)
        #   (start, stop)  -- a range of lines, half open
        if ny is None:
            self._region   = [None, None, None]
            self._sampling = [1, 1, 1]
        else:
            ny = self._CheckDir(ny)
            self._region[ny]   = None
            self._sampling[ny] = 1

    def _CheckNoConflict(self, ny, wanted):
        """Refuse to silently replace a plane by a range or vice versa."""
        current = self._region[ny]
        if current is None:
            return
        has = 'range' if isinstance(current, tuple) else 'plane'
        if has == wanted:
            return          # replacing a setting of the same kind is fine
        raise ValueError(
            'direction "{}" already has a {} set; call ResetRegion("{}") first '
            'if you want a {} instead'.format(self._mesh['names'][ny], has,
                                              self._mesh['names'][ny], wanted))

    def NearestIndex(self, ny, coord):
        """Index of the mesh line closest to *coord* along direction *ny*.

        Parameters
        ----------
        ny : int or str
            Direction, as 0/1/2 or a coordinate name ('x', 'rho', ...).
        coord : float
            Coordinate in SI units, i.e. metres for lengths and radians for
            angles -- the same units as ``GetMesh()['lines']``.
        """
        ny = self._CheckDir(ny)
        return int(np.argmin(np.abs(self._mesh['lines'][ny] - coord)))

    def SetPlane(self, ny, pos=None, idx=None):
        """Restrict all field reads to a single plane normal to *ny*.

        The plane axis collapses, so a 3D vector dump then yields data of
        shape (3, N1, N2) instead of (3, Nx, Ny, Nz).

        Parameters
        ----------
        ny : int or str
            Normal direction, as 0/1/2 or a coordinate name ('x', 'rho', ...).
        pos : float, optional
            Position in SI units; the nearest mesh line is used.
        idx : int, optional
            Mesh line index.  Exactly one of `pos` and `idx` must be given.

        There is only ever one plane: setting a plane for a different
        direction replaces the previous one, so switching the slice
        orientation needs no reset.  Ranges and sampling on the other
        directions are kept.  It raises if *this* direction already has a
        range set; use ``ResetRegion(ny)`` to clear it first.
        """
        ny = self._CheckDir(ny)
        self._CheckNoConflict(ny, 'plane')
        if (pos is None) == (idx is None):
            raise ValueError('SetPlane: give exactly one of `pos` or `idx`')
        if pos is not None:
            idx = self.NearestIndex(ny, pos)
        n_max = self.shape[ny]
        if not -n_max <= idx < n_max:
            raise IndexError('SetPlane: index {} out of range for direction {} '
                             'with {} lines'.format(idx, ny, n_max))
        # there is only ever one plane: drop a plane set on another direction,
        # ranges and sampling on the other directions are kept
        for n in range(3):
            if n != ny and isinstance(self._region[n], int):
                self._region[n] = None
        self._region[ny] = int(idx) % n_max

    def SetLine(self, ny, pos=None, idx=None):
        """Restrict all field reads to a single line along direction *ny*.

        The two directions perpendicular to *ny* collapse, so a 3D vector dump
        yields data of shape (3, N) instead of (3, Nx, Ny, Nz).

        Parameters
        ----------
        ny : int or str
            Direction the line runs along, as 0/1/2 or a coordinate name.
        pos : sequence of three floats, optional
            Position in SI units for each direction; the nearest mesh line is
            used.  The entry for the line direction *ny* must be None.
        idx : sequence of three ints, optional
            The same as mesh line indices.  Exactly one of `pos` and `idx`
            must be given.

        The entry for each direction is given by its **position in the
        sequence**, so there is no ambiguity about the order:
        ``SetLine('y', idx=(3, None, 5))`` is a line along y at x-index 3 and
        z-index 5.

        The two perpendicular directions always collapse, replacing whatever
        was set for them.  For the line direction itself, a setting that would
        leave fewer than two lines -- a plane normal, or a previous line -- is
        reset to the full extent, while an existing range of two or more lines
        is kept.  Sampling is never changed.

        Examples
        --------
        >>> dump.SetLine('x', idx=(None, 3, 5))       # along x at y=3, z=5
        >>> dump.SetLine('z', pos=(0.0, 1e-3, None))  # along z at x=0, y=1 mm
        """
        ny = self._CheckDir(ny)
        if (pos is None) == (idx is None):
            raise ValueError('SetLine: give exactly one of `pos` or `idx`')
        vals = list(pos if pos is not None else idx)
        names = self._mesh['names']
        if len(vals) != 3:
            raise ValueError('SetLine: `{}` must have three entries, one per '
                             'direction {}, with None for the line direction '
                             '"{}"'.format('pos' if pos is not None else 'idx',
                                           tuple(names), names[ny]))
        if vals[ny] is not None:
            raise ValueError('SetLine: entry {} is the line direction "{}" and '
                             'must be None, got {!r}'.format(ny, names[ny],
                                                             vals[ny]))
        for n in range(3):
            if n == ny:
                continue
            if vals[n] is None:
                raise ValueError('SetLine: no position given for direction '
                                 '"{}"'.format(names[n]))
            i = self.NearestIndex(n, vals[n]) if pos is not None else vals[n]
            n_max = self.shape[n]
            if not -n_max <= i < n_max:
                raise IndexError('SetLine: index {} out of range for direction '
                                 '"{}" with {} lines'.format(i, names[n], n_max))
            self._region[n] = int(i) % n_max
        # the line direction has to extend: drop a setting that would leave a
        # single line (a former plane normal or line), keep a real range
        if self._SelectionLength(ny) < 2:
            self._region[ny] = None

    def SetRange(self, ny, start=None, stop=None, idx_start=None, idx_stop=None):
        """Restrict all field reads to a sub-range along direction *ny*.

        Parameters
        ----------
        ny : int or str
            Direction, as 0/1/2 or a coordinate name ('x', 'rho', ...).
        start, stop : float, optional
            Range limits in SI units.  The nearest mesh lines are used and
            both limits are *inclusive*.
        idx_start, idx_stop : int, optional
            Range limits as mesh line indices, half open as usual in Python
            (`idx_stop` is not included).  Cannot be combined with
            `start`/`stop`.

        Calling `SetRange` again for the same direction replaces the range.  It
        raises if that direction already has a plane set; use
        ``ResetRegion(ny)`` to clear it first.
        """
        ny = self._CheckDir(ny)
        self._CheckNoConflict(ny, 'range')
        by_coord = start is not None or stop is not None
        by_index = idx_start is not None or idx_stop is not None
        if by_coord and by_index:
            raise ValueError('SetRange: give either `start`/`stop` or '
                             '`idx_start`/`idx_stop`, not both')
        if not by_coord and not by_index:
            raise ValueError('SetRange: no range given')
        if by_coord:
            i0 = 0 if start is None else self.NearestIndex(ny, start)
            i1 = self.shape[ny] if stop is None else self.NearestIndex(ny, stop) + 1
        else:
            i0, i1 = idx_start, idx_stop
        self._region[ny] = (i0, i1)

    def SetSampling(self, *factors):
        """Sub-sample the field data by the given step in each direction.

        Accepts either a single factor applied to all three directions, or
        one factor per direction, e.g. ``SetSampling(2)`` or
        ``SetSampling(2, 2, 1)``.  Sub-sampling is applied by HDF5 while
        reading, it does not interpolate.
        """
        if len(factors) == 1:
            factors = factors * 3
        if len(factors) != 3:
            raise ValueError('SetSampling: give one factor, or one per direction')
        if any(int(f) < 1 for f in factors):
            raise ValueError('SetSampling: factors must be >= 1')
        self._sampling = [int(f) for f in factors]

    def GetMesh(self, region=False):
        """Return the mesh of the dump.

        Parameters
        ----------
        region : bool, optional
            If True, return only the mesh lines covered by the currently
            configured region and sampling, i.e. the lines matching the field
            data returned by the getters.  A plane direction then yields a
            single-element array.

        Returns
        -------
        mesh : dict
            * `lines`   : list of the three coordinate vectors, in SI units,
              i.e. metres for lengths and radians for angles
            * `names`   : the corresponding coordinate names, e.g. ``['x','y','z']``
            * `type`    : 0 --> Cartesian, 1 --> cylindrical, 2 --> spherical
            * `scaling` : the simulation length unit in metres (e.g. 1e-3 for a
              mm mesh); divide `lines` by it to get the drawing units
        """
        mesh = dict(self._mesh)
        mesh['lines'] = list(self._mesh['lines'])
        if region:
            sel = self._SpatialSelection()
            mesh['lines'] = [np.atleast_1d(l[s]) for l, s in zip(mesh['lines'], sel)]
        return mesh

    ###########################################################################
    # reading field data
    ###########################################################################

    def _SpatialSelection(self):
        """The configured region as a tuple of three slices/ints, x-y-z order."""
        sel = []
        for n in range(3):
            r, step = self._region[n], self._sampling[n]
            if isinstance(r, tuple):
                sel.append(slice(r[0], r[1], step))
            elif r is None:
                sel.append(slice(None, None, step))
            else:
                sel.append(r)
        return tuple(sel)

    def _SelectionLength(self, ny):
        """Number of lines direction *ny* currently contributes."""
        sel = self._SpatialSelection()[ny]
        if not isinstance(sel, slice):
            return 1
        return len(range(*sel.indices(self.shape[ny])))

    def _BuildIndex(self, component):
        """Map the configured region onto the on-disk axis order."""
        sel = list(self._SpatialSelection())
        if self._legacy:                        # on disk as (..,Nz,Ny,Nx)
            sel = sel[::-1]
        if self._is_vector:
            sel = [slice(None) if component is None else component] + sel
        return tuple(sel)

    def _FixOrder(self, data, index):
        """Reverse the spatial axes of a legacy array back to x-inner order."""
        if not self._legacy or data.ndim < 2:
            return data
        # the component axis survives only if it was not indexed with an int
        offset = 1 if (self._is_vector and isinstance(index[0], slice)) else 0
        perm = list(range(offset)) + list(range(data.ndim - 1, offset - 1, -1))
        return np.transpose(data, perm)

    def _ReadDataset(self, grp, name, component):
        index = self._BuildIndex(component)
        if name in grp:
            # h5py maps the compound {r,i} type of a complex FD dump onto a
            # native complex array by itself, see h5py's complex_names config
            data = grp[name][index]
        elif name + '_real' in grp:
            # legacy format: real and imaginary part in two separate datasets.
            # Combined by hand rather than via `real + 1j*imag`, which would
            # promote float32 data to complex128.
            real = grp[name + '_real'][index]
            imag = grp[name + '_imag'][index]
            data = np.empty(real.shape, dtype=np.complex128
                            if real.dtype == np.float64 else np.complex64)
            data.real = real
            data.imag = imag
        else:
            raise KeyError('"{}" does not contain the dataset {}/{}'.format(
                self.file.filename, grp.name, name))
        return self._FixOrder(data, index)

    def _TDName(self, t_idx):
        if isinstance(t_idx, str):
            return t_idx
        if not -len(self._td_names) <= t_idx < len(self._td_names):
            raise IndexError('timestep index {} out of range, "{}" holds {} '
                             'timesteps'.format(t_idx, self.file.filename,
                                                len(self._td_names)))
        return self._td_names[t_idx]

    def _FDName(self, f_idx):
        if isinstance(f_idx, str):
            return f_idx
        if not -len(self._fd_indices) <= f_idx < len(self._fd_indices):
            raise IndexError('frequency index {} out of range, "{}" holds {} '
                             'frequencies'.format(f_idx, self.file.filename,
                                                  len(self._fd_indices)))
        return 'f{}'.format(self._fd_indices[f_idx])

    def _Group(self, domain):
        path = 'FieldData/' + domain
        if path not in self.file:
            raise KeyError('"{}" does not contain any /{} data'.format(
                self.file.filename, path))
        return self.file[path]

    def GetFieldAtIndex(self, f_idx=None, t_idx=None, component=None):
        """Read one field sample, addressed by its index in the file.

        Parameters
        ----------
        f_idx : int or str, optional
            Frequency index, or a dataset name such as ``'f0'``.
        t_idx : int or str, optional
            Position of the timestep in the file, or a dataset name such as
            ``'000100'``.  Exactly one of `f_idx` and `t_idx` must be given.
        component : int or str, optional
            Read only this vector component; by default all three are read.

        Returns
        -------
        data : ndarray
            Shape (3, Nx, Ny, Nz) for a vector dump, (Nx, Ny, Nz) for a scalar
            one, reduced by the configured region, sampling and `component`.
            Frequency domain data is complex, time domain data is real.
        """
        if (f_idx is None) == (t_idx is None):
            raise ValueError('give exactly one of `f_idx` or `t_idx`')
        if component is not None:
            component = self._CheckDir(component)
        if f_idx is not None:
            grp = self._Group('FD')
            return self._ReadDataset(grp, self._FDName(f_idx), component)
        grp = self._Group('TD')
        return self._ReadDataset(grp, self._TDName(t_idx), component)

    def GetFieldAtFrequency(self, freq, component=None):
        """Read the field at a given frequency, in Hz.

        If the file holds frequency domain data, the matching dataset is read
        directly; the frequency must match one stored in the file to within
        `FREQ_RTOL`.  Otherwise the frequency is computed from the time domain
        data by an on-the-fly DFT, which reads every timestep but holds only
        one of them in memory at a time.

        Parameters
        ----------
        freq : float
            Frequency in Hz.
        component : int or str, optional
            Read only this vector component; by default all three are read.
        """
        if self.IsFD():
            f_idx = self._MatchFrequency(freq)
            if f_idx is not None:
                return self.GetFieldAtIndex(f_idx=f_idx, component=component)
            if not self.IsTD():
                raise ValueError(
                    '{:g} Hz is not stored in "{}", available frequencies are '
                    '{}'.format(freq, self.file.filename, self.frequencies))
        return self._DFT(freq, component)

    def _MatchFrequency(self, freq):
        """Index of the stored frequency matching *freq*, or None."""
        if not self.GetNumFrequencies():
            return None
        n = int(np.argmin(np.abs(self.frequencies - freq)))
        if np.isclose(self.frequencies[n], freq, rtol=self.FREQ_RTOL, atol=0.0):
            return n
        return None

    def _DFT(self, freq, component):
        """Single frequency DFT of the time domain data, one timestep at a time."""
        if not self.IsTD():
            raise ValueError('"{}" contains no time domain data to transform'.format(
                self.file.filename))
        grp = self._Group('TD')
        times = self.GetTimes()
        if len(times) < 2:
            raise ValueError('need at least two timesteps for a DFT, "{}" has '
                             '{}'.format(self.file.filename, len(times)))
        dt = times[1] - times[0]
        accum = None
        for name, t in zip(self._td_names, times):
            data = self._ReadDataset(grp, name, component)
            if accum is None:
                c_type = np.complex64 if data.dtype == np.float32 else np.complex128
                accum = np.zeros(data.shape, dtype=c_type)
            accum += data * np.exp(-2j*np.pi*freq*t)
        return 2 * accum * dt     # single-sided spectrum

    def IterFD(self, component=None):
        """Iterate over all frequency domain samples.

        Yields
        ------
        (freq, data) : tuple of float and ndarray
            The frequency in Hz and the field data, see `GetFieldAtIndex`.
        """
        for n in range(self.GetNumFrequencies()):
            yield float(self.frequencies[n]), \
                  self.GetFieldAtIndex(f_idx=n, component=component)

    def IterTD(self, component=None):
        """Iterate over all recorded timesteps.

        Yields
        ------
        (time, data) : tuple of float and ndarray
            The simulation time in s and the field data, see `GetFieldAtIndex`.
        """
        grp = self._Group('TD')
        if component is not None:
            component = self._CheckDir(component)
        for name in self._td_names:
            yield self._TimeOf(grp, name), self._ReadDataset(grp, name, component)

    def GetAttributes(self, f_idx=None, t_idx=None):
        """Collect the attributes applying to one sample, without reading it.

        Attributes are taken from three levels in order of increasing
        precedence: the file root, the ``/FieldData/{FD,TD}`` group and the
        dataset itself.  Later levels overwrite earlier ones when the same key
        appears at several levels; in particular the `frequency` array of the
        FD group is overwritten by the scalar `frequency` of the dataset.
        """
        if (f_idx is None) == (t_idx is None):
            raise ValueError('give exactly one of `f_idx` or `t_idx`')
        domain = 'FD' if f_idx is not None else 'TD'
        grp = self._Group(domain)
        name = self._FDName(f_idx) if f_idx is not None else self._TDName(t_idx)
        if name not in grp:
            name = name + '_real'
        if name not in grp:
            raise KeyError('"{}" does not contain the dataset /FieldData/{}/{}'.format(
                self.file.filename, domain, name))
        attrs = dict(self._root_attrs)
        attrs.update(grp.attrs)
        attrs.update(grp[name].attrs)
        return attrs


def get_resource_path(*parts):
    """
    Absolute path of a data file shipped with openEMS, e.g.

    >>> get_resource_path('phantoms', 'phantom_head_298MHz.h5')

    The data files are bundled with this python package, so scripts using them
    work from any directory.  A source tree next to this package and an openEMS
    installation (``OPENEMS_INSTALL_PATH``) are searched as a fallback.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [os.path.join(here, 'resources'),               # bundled in the wheel
             os.path.join(here, '..', '..', 'resources')]   # openEMS source tree
    for env in ('OPENEMS_INSTALL_PATH', 'CSXCAD_INSTALL_PATH'):
        prefix = os.environ.get(env, None)
        if prefix:
            roots.append(os.path.join(prefix, 'share', 'openEMS', 'resources'))
            roots.append(os.path.join(prefix, 'resources'))  # windows package

    tried = []
    for root in roots:
        path = os.path.normpath(os.path.join(root, *parts))
        if os.path.exists(path):
            return path
        tried.append(path)

    raise FileNotFoundError('openEMS resource "{}" not found, tried:\n  {}'.format(
                            os.path.join(*parts), '\n  '.join(tried)))


if __name__=="__main__":
    import pylab as plt

    t = np.linspace(0,2,201)

    s = np.sin(2*np.pi*2*t)
    plt.plot(t,s)

    f = np.linspace(0,3,101)
    sf = DFT_time2freq(t, s, f, 'periodic')

    plt.figure()
    plt.plot(f, np.abs(sf))

    plt.show()


