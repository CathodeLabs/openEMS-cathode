/*
*	Copyright (C) 2012-2014 Thorsten Liebig (Thorsten.Liebig@gmx.de)
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "nf2ff_calc.h"
#include "../tools/useful.h"
#include "../tools/constants.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

using namespace std;

// lanes of the complex dot product; the inner loop over them is what the compiler vectorizes
#define NF2FF_LANES 4

namespace
{

// Reusable thread pool local to nf2ff to avoid spawning OS threads on every plane/frequency
class NF2FFThreadPool
{
public:
	~NF2FFThreadPool()
	{
		{
			lock_guard<mutex> lk(m_workMutex);
			m_stop = true;
			++m_generation;
		}
		m_cvStart.notify_all();
		for (auto& th : m_workers)
			if (th.joinable())
				th.join();
	}

	void ParallelRange(size_t count, unsigned int numThreads,
	                   const function<void(unsigned int, size_t, size_t)>& fn)
	{
		if (count == 0)
			return;
		unsigned int nThreads = (unsigned int)min<size_t>(max(1u, numThreads), count);
		if (nThreads <= 1)
		{
			fn(0, 0, count);
			return;
		}

		// Try to acquire exclusive dispatch rights; fall back cleanly if nested/concurrent
		unique_lock<mutex> dispatchLock(m_dispatchMutex, try_to_lock);
		if (!dispatchLock.owns_lock())
		{
			ParallelFor(count, nThreads, fn);
			return;
		}

		EnsureWorkers(nThreads - 1);

		{
			lock_guard<mutex> lk(m_workMutex);
			m_fn = &fn;
			m_count = count;
			m_activeThreads = nThreads;
			m_error = nullptr;
			m_remaining.store(nThreads - 1, memory_order_release);
			++m_generation;
		}
		m_cvStart.notify_all();

		// Run chunk 0 on the calling thread
		RunChunk(0, &fn, count, nThreads);

		// Wait for workers
		if (m_remaining.load(memory_order_acquire) > 0)
		{
			unique_lock<mutex> lk(m_doneMutex);
			m_cvDone.wait(lk, [&]() { return m_remaining.load(memory_order_acquire) == 0; });
		}

		exception_ptr err;
		{
			lock_guard<mutex> lk(m_workMutex);
			err = m_error;
			m_fn = nullptr;
		}
		if (err)
			rethrow_exception(err);
	}

private:
	void EnsureWorkers(unsigned int needed)
	{
		if (m_workers.size() >= needed)
			return;
		uint64_t initGen = 0;
		{
			lock_guard<mutex> lk(m_workMutex);
			initGen = m_generation;
		}
		while (m_workers.size() < needed)
		{
			unsigned int workerIdx = (unsigned int)m_workers.size() + 1;
			m_workers.emplace_back([this, workerIdx, initGen]() { WorkerLoop(workerIdx, initGen); });
		}
	}

	void RunChunk(unsigned int t, const function<void(unsigned int, size_t, size_t)>* fn,
	              size_t count, unsigned int activeThreads)
	{
		const size_t q = count / activeThreads;
		const size_t r = count % activeThreads;
		const size_t begin = t * q + min<size_t>(t, r);
		const size_t end = begin + q + ((t < r) ? 1 : 0);
		try
		{
			(*fn)(t, begin, end);
		}
		catch (...)
		{
			lock_guard<mutex> lk(m_errorMutex);
			if (!m_error)
				m_error = current_exception();
		}
	}

	void WorkerLoop(unsigned int workerIdx, uint64_t seenGen)
	{
		for (;;)
		{
			const function<void(unsigned int, size_t, size_t)>* fn = nullptr;
			size_t count = 0;
			unsigned int active = 0;
			{
				unique_lock<mutex> lk(m_workMutex);
				m_cvStart.wait(lk, [&]() { return m_generation != seenGen; });
				seenGen = m_generation;
				if (m_stop)
					return;
				fn = m_fn;
				count = m_count;
				active = m_activeThreads;
			}
			if (workerIdx < active && fn)
			{
				RunChunk(workerIdx, fn, count, active);
				if (m_remaining.fetch_sub(1, memory_order_acq_rel) == 1)
				{
					lock_guard<mutex> lk(m_doneMutex);
					m_cvDone.notify_one();
				}
			}
		}
	}

	mutex m_dispatchMutex;
	mutex m_workMutex;
	mutex m_doneMutex;
	mutex m_errorMutex;
	condition_variable m_cvStart;
	condition_variable m_cvDone;
	vector<thread> m_workers;
	uint64_t m_generation = 0;
	bool m_stop = false;

	const function<void(unsigned int, size_t, size_t)>* m_fn = nullptr;
	size_t m_count = 0;
	unsigned int m_activeThreads = 1;
	atomic<unsigned int> m_remaining{0};
	exception_ptr m_error;
};

NF2FFThreadPool& GetThreadPool()
{
	static NF2FFThreadPool pool;
	return pool;
}

static inline unsigned int ChooseThreads(size_t workUnits, size_t minWorkPerThread, unsigned int maxThreads)
{
	if (maxThreads <= 1 || workUnits < 2 * minWorkPerThread)
		return 1;
	size_t want = workUnits / minWorkPerThread;
	return (unsigned int)min<size_t>(maxThreads, max<size_t>(1, want));
}

// Exponential-of-Semicircle (ES) NUFFT kernel (Barnett 2019)
// w = 10, sigma = 2.0, beta = 2.30 * w -> 1D error ~7.3e-9, deg-8 Horner poly error ~2.8e-9
// (40x below IEEE 754 float machine epsilon; padded to 12 for aligned 4-wide SIMD)
constexpr int ES_W = 10;
constexpr int ES_WPAD = 12;
constexpr double ES_SIGMA = 2.0;
constexpr double ES_BETA = 2.30 * ES_W;
constexpr int ES_DEG = 8;
constexpr int ES_GL_N = 32;

struct ESKernel
{
	double gl_z[ES_GL_N];
	double gl_wz_phi[ES_GL_N];
	// poly_Cf[d][a]: float Horner coeffs in t = u - 0.5, padded to ES_WPAD for clean 4-wide SIMD
	alignas(16) float poly_Cf[ES_DEG + 1][ES_WPAD];
	double poly_Cd[ES_DEG + 1][ES_W];

	ESKernel()
	{
		// 1) 32-point Gauss-Legendre nodes/weights on [-1, 1], mapped to [0, 1]
		constexpr int half = ES_GL_N / 2;
		double x_gl[ES_GL_N], w_gl[ES_GL_N];
		for (int i = 0; i < half; ++i)
		{
			double x = cos(PI * (i + 0.75) / (ES_GL_N + 0.5));
			double pp = 0.0;
			for (int it = 0; it < 12; ++it)
			{
				double p1 = 1.0, p2 = 0.0;
				for (int j = 1; j <= ES_GL_N; ++j)
				{
					double p3 = p2;
					p2 = p1;
					p1 = ((2.0 * j - 1.0) * x * p2 - (j - 1.0) * p3) / j;
				}
				pp = ES_GL_N * (x * p1 - p2) / (x * x - 1.0);
				double dx = p1 / pp;
				x -= dx;
				if (fabs(dx) < 1e-16)
					break;
			}
			double w = 2.0 / ((1.0 - x * x) * pp * pp);
			x_gl[i] = -x;
			x_gl[ES_GL_N - 1 - i] = x;
			w_gl[i] = w;
			w_gl[ES_GL_N - 1 - i] = w;
		}
		for (int i = 0; i < ES_GL_N; ++i)
		{
			double z = 0.5 * (x_gl[i] + 1.0);
			double wz = 0.5 * w_gl[i];
			gl_z[i] = z;
			gl_wz_phi[i] = wz * exp(ES_BETA * (sqrt(max(0.0, 1.0 - z * z)) - 1.0));
		}

		// 2) Degree-ES_DEG Chebyshev interpolant on u in [0, 1] converted to monomial basis in t = u - 0.5
		constexpr int Nch = ES_DEG + 1;
		double cos_tbl[Nch][Nch];
		double u_nodes[Nch];
		for (int k = 0; k < Nch; ++k)
		{
			double ang = (2.0 * k + 1.0) * PI / (2.0 * Nch);
			u_nodes[k] = 0.5 + 0.5 * cos(ang);
			for (int m = 0; m < Nch; ++m)
				cos_tbl[m][k] = cos(m * ang);
		}
		double Tpoly[Nch][Nch] = {};
		Tpoly[0][0] = 1.0;
		Tpoly[1][1] = 2.0;
		for (int m = 2; m < Nch; ++m)
		{
			for (int d = 0; d < Nch; ++d)
				Tpoly[m][d] = -Tpoly[m - 2][d];
			for (int d = 1; d < Nch; ++d)
				Tpoly[m][d] += 4.0 * Tpoly[m - 1][d - 1];
		}

		for (int d = 0; d <= ES_DEG; ++d)
			for (int a = 0; a < ES_WPAD; ++a)
				poly_Cf[d][a] = 0.0f;

		for (int a = 0; a < ES_W; ++a)
		{
			double y[Nch];
			for (int k = 0; k < Nch; ++k)
			{
				double z = ((ES_W / 2 - 1 - a) + u_nodes[k]) / (0.5 * ES_W);
				double s = 1.0 - z * z;
				y[k] = (s > 0.0) ? exp(ES_BETA * (sqrt(s) - 1.0)) : exp(-ES_BETA);
			}
			double mon[Nch] = {};
			for (int m = 0; m < Nch; ++m)
			{
				double sum = 0.0;
				for (int k = 0; k < Nch; ++k)
					sum += y[k] * cos_tbl[m][k];
				double cm = ((m == 0) ? 1.0 : 2.0) / Nch * sum;
				for (int d = 0; d <= m; ++d)
					mon[d] += cm * Tpoly[m][d];
			}
			for (int d = 0; d <= ES_DEG; ++d)
			{
				poly_Cd[d][a] = mon[ES_DEG - d];
				poly_Cf[d][a] = (float)mon[ES_DEG - d];
			}
		}
	}

	inline double InvPhiHatOverDk(double dk, double x) const
	{
		const double arg0 = 0.5 * ES_W * dk * x;
		double sum = 0.0;
		for (int j = 0; j < ES_GL_N; ++j)
			sum += gl_wz_phi[j] * cos(arg0 * gl_z[j]);
		return 1.0 / (ES_W * sum);
	}

	inline void EvalWeightsF(double u_frac, float w[ES_WPAD]) const
	{
		const float t = (float)(u_frac - 0.5);
		for (int a = 0; a < ES_WPAD; ++a)
			w[a] = poly_Cf[0][a];
		for (int d = 1; d <= ES_DEG; ++d)
		{
			const float* cd = poly_Cf[d];
			for (int a = 0; a < ES_WPAD; ++a)
				w[a] = w[a] * t + cd[a];
		}
	}

	inline void EvalWeightsD(double u_frac, double w[ES_W]) const
	{
		const double t = u_frac - 0.5;
		for (int a = 0; a < ES_W; ++a)
			w[a] = poly_Cd[0][a];
		for (int d = 1; d <= ES_DEG; ++d)
		{
			const double* cd = poly_Cd[d];
			for (int a = 0; a < ES_W; ++a)
				w[a] = w[a] * t + cd[a];
		}
	}
};

const ESKernel& GetESKernel()
{
	static const ESKernel kernel;
	return kernel;
}

struct AxisGrid1D
{
	double c_mid = 0.0;
	double H = 0.0;
	double k0 = 0.0;
	double dk = 1.0;
	double inv_dk = 1.0;
	int Nk = 1;
	bool trivial = true;
	vector<double> A_re; // [Nk][N]
	vector<double> A_im; // [Nk][N]
};

static inline int EstimateAxisNk(const double* coords, unsigned int N, double k_max, double& c_mid, double& H)
{
	double mn = coords[0], mx = coords[0];
	for (unsigned int i = 1; i < N; ++i)
	{
		if (coords[i] < mn) mn = coords[i];
		if (coords[i] > mx) mx = coords[i];
	}
	c_mid = 0.5 * (mn + mx);
	H = 0.5 * (mx - mn);
	if (H <= 0.0 || k_max <= 0.0)
		return 1;
	double dk = PI / (ES_SIGMA * H);
	if (!(dk > 0.0) || !isfinite(dk))
		return 1;
	int m_min = (int)floor(-k_max / dk) - ES_W / 2 - 2;
	int m_max = (int)ceil(k_max / dk) + ES_W / 2 + 2;
	return m_max - m_min + 1;
}

static AxisGrid1D BuildAxisGrid1D(const double* coords, unsigned int N, double k_max)
{
	AxisGrid1D g;
	g.Nk = EstimateAxisNk(coords, N, k_max, g.c_mid, g.H);
	if (g.H <= 0.0 || k_max <= 0.0 || g.Nk <= 1)
	{
		g.trivial = true;
		g.Nk = 1;
		g.A_re.assign(N, 1.0);
		g.A_im.assign(N, 0.0);
		return g;
	}
	g.trivial = false;
	g.dk = PI / (ES_SIGMA * g.H);
	g.inv_dk = 1.0 / g.dk;
	int m_min = (int)floor(-k_max / g.dk) - ES_W / 2 - 2;
	g.k0 = m_min * g.dk;

	const ESKernel& es = GetESKernel();
	g.A_re.resize((size_t)g.Nk * N);
	g.A_im.resize((size_t)g.Nk * N);

	vector<double> x(N), inv_phi(N);
	for (unsigned int p = 0; p < N; ++p)
	{
		x[p] = coords[p] - g.c_mid;
		inv_phi[p] = es.InvPhiHatOverDk(g.dk, x[p]);
	}

	for (int m = 0; m < g.Nk; ++m)
	{
		const double km = g.k0 + m * g.dk;
		double* ar = &g.A_re[(size_t)m * N];
		double* ai = &g.A_im[(size_t)m * N];
		for (unsigned int p = 0; p < N; ++p)
		{
			const double arg = km * x[p];
			const double sc = inv_phi[p];
			ar[p] = sc * cos(arg);
			ai[p] = sc * sin(arg);
		}
	}
	return g;
}

// Split-complex matrix multiply: C(M x N) = A(M x K) * B(K x N), 4-row blocked for L1/SIMD reuse
static void ComplexMatMul(size_t M, size_t K, size_t N,
                          const double* A_re, const double* A_im,
                          const double* B_re, const double* B_im,
                          double* C_re, double* C_im,
                          unsigned int numThreads)
{
	auto runRows = [&](size_t iBegin, size_t iEnd) {
		size_t i = iBegin;
		for (; i + 4 <= iEnd; i += 4)
		{
			double* cr0 = C_re + (i + 0) * N; double* ci0 = C_im + (i + 0) * N;
			double* cr1 = C_re + (i + 1) * N; double* ci1 = C_im + (i + 1) * N;
			double* cr2 = C_re + (i + 2) * N; double* ci2 = C_im + (i + 2) * N;
			double* cr3 = C_re + (i + 3) * N; double* ci3 = C_im + (i + 3) * N;
			fill(cr0, cr0 + N, 0.0); fill(ci0, ci0 + N, 0.0);
			fill(cr1, cr1 + N, 0.0); fill(ci1, ci1 + N, 0.0);
			fill(cr2, cr2 + N, 0.0); fill(ci2, ci2 + N, 0.0);
			fill(cr3, cr3 + N, 0.0); fill(ci3, ci3 + N, 0.0);

			const double* ar0 = A_re + (i + 0) * K; const double* ai0 = A_im + (i + 0) * K;
			const double* ar1 = A_re + (i + 1) * K; const double* ai1 = A_im + (i + 1) * K;
			const double* ar2 = A_re + (i + 2) * K; const double* ai2 = A_im + (i + 2) * K;
			const double* ar3 = A_re + (i + 3) * K; const double* ai3 = A_im + (i + 3) * K;

			for (size_t k = 0; k < K; ++k)
			{
				const double a0r = ar0[k], a0i = ai0[k];
				const double a1r = ar1[k], a1i = ai1[k];
				const double a2r = ar2[k], a2i = ai2[k];
				const double a3r = ar3[k], a3i = ai3[k];
				const double* br = B_re + k * N;
				const double* bi = B_im + k * N;
				for (size_t j = 0; j < N; ++j)
				{
					const double b_r = br[j], b_i = bi[j];
					cr0[j] += a0r * b_r - a0i * b_i;
					ci0[j] += a0r * b_i + a0i * b_r;
					cr1[j] += a1r * b_r - a1i * b_i;
					ci1[j] += a1r * b_i + a1i * b_r;
					cr2[j] += a2r * b_r - a2i * b_i;
					ci2[j] += a2r * b_i + a2i * b_r;
					cr3[j] += a3r * b_r - a3i * b_i;
					ci3[j] += a3r * b_i + a3i * b_r;
				}
			}
		}
		for (; i < iEnd; ++i)
		{
			double* cr = C_re + i * N;
			double* ci = C_im + i * N;
			fill(cr, cr + N, 0.0);
			fill(ci, ci + N, 0.0);
			const double* ar = A_re + i * K;
			const double* ai = A_im + i * K;
			for (size_t k = 0; k < K; ++k)
			{
				const double a_r = ar[k], a_i = ai[k];
				const double* br = B_re + k * N;
				const double* bi = B_im + k * N;
				for (size_t j = 0; j < N; ++j)
				{
					const double b_r = br[j], b_i = bi[j];
					cr[j] += a_r * b_r - a_i * b_i;
					ci[j] += a_r * b_i + a_i * b_r;
				}
			}
		}
	};

	const unsigned int useThreads = ChooseThreads(M * K * N, 1000000, numThreads);
	if (useThreads > 1 && M >= 4)
	{
		GetThreadPool().ParallelRange(M, useThreads, [&](unsigned int, size_t b, size_t e) {
			runRows(b, e);
		});
	}
	else
	{
		runRows(0, M);
	}
}

struct OutputAccumContext
{
	ArrayLib::ArrayIJ<complex<double>>* E_theta;
	ArrayLib::ArrayIJ<complex<double>>* E_phi;
	ArrayLib::ArrayIJ<complex<double>>* H_theta;
	ArrayLib::ArrayIJ<complex<double>>* H_phi;
	ArrayLib::ArrayIJ<double>* P_rad;
	float fac_re;
	float fac_im;
	float fZ0;
	float inv_fZ0;
	double inv_2fZ0;
	unsigned int numComp;
	int comp[6];
};

// Pure scalar complex arithmetic avoids __mulsc3 / __divsc3 libcalls on every angle!
template <typename RealT>
static inline void AccumulateAngle(const OutputAccumContext& out,
                                   unsigned int tn, unsigned int pn,
                                   double sinT, double cosT, double sinP, double cosP,
                                   const RealT* S_interleaved,
                                   double shift_re, double shift_im,
                                   double& local_P_max)
{
	double Jr[3] = {0.0, 0.0, 0.0}, Ji[3] = {0.0, 0.0, 0.0};
	double Mr[3] = {0.0, 0.0, 0.0}, Mi[3] = {0.0, 0.0, 0.0};
	for (unsigned int c = 0; c < out.numComp; ++c)
	{
		const double sr = (double)S_interleaved[2 * c + 0];
		const double si = (double)S_interleaved[2 * c + 1];
		const double vr = sr * shift_re - si * shift_im;
		const double vi = sr * shift_im + si * shift_re;
		const int cc = out.comp[c];
		if (cc < 3)
		{
			Jr[cc] = vr;
			Ji[cc] = vi;
		}
		else
		{
			Mr[cc - 3] = vr;
			Mi[cc - 3] = vi;
		}
	}

	const double cTcP = cosT * cosP;
	const double cTsP = cosT * sinP;
	const float Nt_r = (float)(Jr[0] * cTcP + Jr[1] * cTsP - Jr[2] * sinT);
	const float Nt_i = (float)(Ji[0] * cTcP + Ji[1] * cTsP - Ji[2] * sinT);
	const float Np_r = (float)(Jr[1] * cosP - Jr[0] * sinP);
	const float Np_i = (float)(Ji[1] * cosP - Ji[0] * sinP);
	const float Lt_r = (float)(Mr[0] * cTcP + Mr[1] * cTsP - Mr[2] * sinT);
	const float Lt_i = (float)(Mi[0] * cTcP + Mi[1] * cTsP - Mi[2] * sinT);
	const float Lp_r = (float)(Mr[1] * cosP - Mr[0] * sinP);
	const float Lp_i = (float)(Mi[1] * cosP - Mi[0] * sinP);

	const float fr = out.fac_re, fi = out.fac_im;
	const float z0 = out.fZ0, iz0 = out.inv_fZ0;

	const float a1r = Lp_r + z0 * Nt_r, a1i = Lp_i + z0 * Nt_i;
	const float a2r = Lt_r - z0 * Np_r, a2i = Lt_i - z0 * Np_i;
	const float a3r = Np_r - Lt_r * iz0, a3i = Np_i - Lt_i * iz0;
	const float a4r = Nt_r + Lp_r * iz0, a4i = Nt_i + Lp_i * iz0;

	complex<double>& eth = (*out.E_theta)(tn, pn);
	complex<double>& eph = (*out.E_phi)(tn, pn);
	complex<double>& hth = (*out.H_theta)(tn, pn);
	complex<double>& hph = (*out.H_phi)(tn, pn);

	const double er = eth.real() - (double)(fr * a1r - fi * a1i);
	const double ei = eth.imag() - (double)(fr * a1i + fi * a1r);
	const double pr = eph.real() + (double)(fr * a2r - fi * a2i);
	const double pi = eph.imag() + (double)(fr * a2i + fi * a2r);

	eth = complex<double>(er, ei);
	eph = complex<double>(pr, pi);
	hth += complex<double>((double)(fr * a3r - fi * a3i), (double)(fr * a3i + fi * a3r));
	hph -= complex<double>((double)(fr * a4r - fi * a4i), (double)(fr * a4i + fi * a4r));

	const double prad = (er * er + ei * ei + pr * pr + pi * pi) * out.inv_2fZ0;
	(*out.P_rad)(tn, pn) = prad;
	if (prad > local_P_max)
		local_P_max = prad;
}

// 1D ES interpolation (float, scale-normalized) over array V[Nk][2*NC]
template <int NC>
static inline void Interp1DF(const ESKernel& es, const AxisGrid1D& g,
                             const float* V, double k_val, float out[2 * NC])
{
	if (g.trivial)
	{
		for (int c = 0; c < 2 * NC; ++c)
			out[c] = V[c];
		return;
	}
	const double u = (k_val - g.k0) * g.inv_dk;
	const double uf = floor(u);
	int i0 = (int)uf - (ES_W / 2 - 1);
	if (i0 < 0) i0 = 0;
	if (i0 + ES_W > g.Nk) i0 = g.Nk - ES_W;
	alignas(16) float w[ES_WPAD];
	es.EvalWeightsF(u - uf, w);

	for (int c = 0; c < 2 * NC; ++c)
		out[c] = 0.0f;
	const float* base = V + (size_t)i0 * (2 * NC);
	for (int a = 0; a < ES_W; ++a)
	{
		const float wa = w[a];
		const float* src = base + (size_t)a * (2 * NC);
		for (int c = 0; c < 2 * NC; ++c)
			out[c] += wa * src[c];
	}
}

// 2D ES interpolation (float, scale-normalized) over U[Nk_P][Nk_PP][2*NC]
// 4-wide NEON vectorizes 2*NC = 8 floats into 2 registers per FMA step!
template <int NC>
static inline void Interp2DF(const ESKernel& es, const AxisGrid1D& gP, const AxisGrid1D& gPP,
                             const float* U, double kP, double kPP, float out[2 * NC])
{
	if (gP.trivial)
	{
		Interp1DF<NC>(es, gPP, U, kPP, out);
		return;
	}
	if (gPP.trivial)
	{
		Interp1DF<NC>(es, gP, U, kP, out);
		return;
	}

	const double uP = (kP - gP.k0) * gP.inv_dk;
	const double uPf = floor(uP);
	int i0 = (int)uPf - (ES_W / 2 - 1);
	if (i0 < 0) i0 = 0;
	if (i0 + ES_W > gP.Nk) i0 = gP.Nk - ES_W;
	alignas(16) float wP[ES_WPAD];
	es.EvalWeightsF(uP - uPf, wP);

	const double uPP = (kPP - gPP.k0) * gPP.inv_dk;
	const double uPPf = floor(uPP);
	int j0 = (int)uPPf - (ES_W / 2 - 1);
	if (j0 < 0) j0 = 0;
	if (j0 + ES_W > gPP.Nk) j0 = gPP.Nk - ES_W;
	alignas(16) float wPP[ES_WPAD];
	es.EvalWeightsF(uPP - uPPf, wPP);

	for (int c = 0; c < 2 * NC; ++c)
		out[c] = 0.0f;

	const size_t rowStride = (size_t)gPP.Nk * (2 * NC);
	for (int a = 0; a < ES_W; ++a)
	{
		const float* row = U + (size_t)(i0 + a) * rowStride + (size_t)j0 * (2 * NC);
		float tmp[2 * NC] = {};
		for (int b = 0; b < ES_W; ++b)
		{
			const float wb = wPP[b];
			const float* uptr = row + (size_t)b * (2 * NC);
			for (int c = 0; c < 2 * NC; ++c)
				tmp[c] += wb * uptr[c];
		}
		const float wa = wP[a];
		for (int c = 0; c < 2 * NC; ++c)
			out[c] += wa * tmp[c];
	}
}

// Convert double U_packed -> scale-normalized float U_f so Stage B never underflows/overflows
static double NormalizeToFloat(const vector<double>& src, vector<float>& dst)
{
	double maxAbs = 0.0;
	for (double v : src)
	{
		double av = fabs(v);
		if (av > maxAbs) maxAbs = av;
	}
	dst.resize(src.size());
	if (maxAbs == 0.0)
	{
		fill(dst.begin(), dst.end(), 0.0f);
		return 0.0;
	}
	const double invScale = 1.0 / maxAbs;
	for (size_t i = 0; i < src.size(); ++i)
		dst[i] = (float)(src[i] * invScale);
	return maxAbs;
}

// Stage A for separable 2D grid: U[mP][mPP][2*NC] from F_re/F_im[p][c*N_PP + q] (in double)
static void BuildSeparableU(unsigned int numP, unsigned int numPP, unsigned int numComp,
                            const double* F_re, const double* F_im,
                            const AxisGrid1D& gP, const AxisGrid1D& gPP,
                            vector<double>& U_packed,
                            unsigned int numThreads)
{
	const size_t NkP = (size_t)gP.Nk;
	const size_t NkPP = (size_t)gPP.Nk;
	const size_t NC = (size_t)numComp;

	const size_t costPFirst = NkP * numP * numPP + NkP * NkPP * numPP;
	const size_t costPPFirst = NkPP * numP * numPP + NkP * NkPP * numP;

	vector<double> U_re(NkP * NC * NkPP);
	vector<double> U_im(NkP * NC * NkPP);

	vector<double> APP_T_re((size_t)numPP * NkPP);
	vector<double> APP_T_im((size_t)numPP * NkPP);
	for (size_t m = 0; m < NkPP; ++m)
		for (unsigned int q = 0; q < numPP; ++q)
		{
			APP_T_re[(size_t)q * NkPP + m] = gPP.A_re[m * numPP + q];
			APP_T_im[(size_t)q * NkPP + m] = gPP.A_im[m * numPP + q];
		}

	if (costPFirst <= costPPFirst)
	{
		const size_t Kcol = NC * numPP;
		vector<double> T_re(NkP * Kcol), T_im(NkP * Kcol);
		ComplexMatMul(NkP, numP, Kcol,
		              gP.A_re.data(), gP.A_im.data(),
		              F_re, F_im,
		              T_re.data(), T_im.data(), numThreads);

		ComplexMatMul(NkP * NC, numPP, NkPP,
		              T_re.data(), T_im.data(),
		              APP_T_re.data(), APP_T_im.data(),
		              U_re.data(), U_im.data(), numThreads);
	}
	else
	{
		vector<double> T_re((size_t)numP * NC * NkPP);
		vector<double> T_im((size_t)numP * NC * NkPP);
		ComplexMatMul((size_t)numP * NC, numPP, NkPP,
		              F_re, F_im,
		              APP_T_re.data(), APP_T_im.data(),
		              T_re.data(), T_im.data(), numThreads);

		ComplexMatMul(NkP, numP, NC * NkPP,
		              gP.A_re.data(), gP.A_im.data(),
		              T_re.data(), T_im.data(),
		              U_re.data(), U_im.data(), numThreads);
	}

	U_packed.resize(NkP * NkPP * 2 * NC);
	for (size_t mP = 0; mP < NkP; ++mP)
	{
		for (size_t c = 0; c < NC; ++c)
		{
			const double* sr = &U_re[(mP * NC + c) * NkPP];
			const double* si = &U_im[(mP * NC + c) * NkPP];
			for (size_t mPP = 0; mPP < NkPP; ++mPP)
			{
				double* dst = &U_packed[(mP * NkPP + mPP) * (2 * NC) + 2 * c];
				dst[0] = sr[mPP];
				dst[1] = si[mPP];
			}
		}
	}
}

// Stage B for ny==0 (P=y, PP=z) or ny==1 (P=z, PP=x or r): z depends ONLY on theta!
template <int NC>
static double RunStageB_AxisZ(const AxisGrid1D& gP, const AxisGrid1D& gPP,
                              const vector<double>& U_double,
                              int ny, int MeshType, double cosA0, double sinA0,
                              double k, const double dShift[3],
                              unsigned int numTheta, unsigned int numPhi,
                              const double* sinTheta, const double* cosTheta,
                              const double* sinPhi, const double* cosPhi,
                              const OutputAccumContext& out,
                              unsigned int numThreads)
{
	const ESKernel& es = GetESKernel();
	const bool zIsPP = (ny == 0);
	const AxisGrid1D& gZ = zIsPP ? gPP : gP;
	const AxisGrid1D& gV = zIsPP ? gP : gPP;
	const size_t NkV = (size_t)gV.Nk;
	const size_t NkPP = (size_t)gPP.Nk;

	vector<float> U_f;
	const double scale = NormalizeToFloat(U_double, U_f);
	const float* U_ptr = U_f.data();

	// Pre-contract Z-dimension for each theta -> V_all[tn][NkV][2*NC]
	vector<float> V_all((size_t)numTheta * NkV * (2 * NC));
	for (unsigned int tn = 0; tn < numTheta; ++tn)
	{
		const double kz = k * cosTheta[tn];
		float* Vtn = &V_all[(size_t)tn * NkV * (2 * NC)];
		if (gZ.trivial)
		{
			copy(U_ptr, U_ptr + NkV * (2 * NC), Vtn);
			continue;
		}
		const double uz = (kz - gZ.k0) * gZ.inv_dk;
		const double uzf = floor(uz);
		int z0 = (int)uzf - (ES_W / 2 - 1);
		if (z0 < 0) z0 = 0;
		if (z0 + ES_W > gZ.Nk) z0 = gZ.Nk - ES_W;
		alignas(16) float wz[ES_WPAD];
		es.EvalWeightsF(uz - uzf, wz);

		if (zIsPP)
		{
			for (size_t mv = 0; mv < NkV; ++mv)
			{
				float* dst = Vtn + mv * (2 * NC);
				for (int c = 0; c < 2 * NC; ++c)
					dst[c] = 0.0f;
				const float* row = U_ptr + (mv * NkPP + (size_t)z0) * (2 * NC);
				for (int a = 0; a < ES_W; ++a)
				{
					const float wa = wz[a];
					const float* src = row + (size_t)a * (2 * NC);
					for (int c = 0; c < 2 * NC; ++c)
						dst[c] += wa * src[c];
				}
			}
		}
		else
		{
			fill(Vtn, Vtn + NkV * (2 * NC), 0.0f);
			for (int a = 0; a < ES_W; ++a)
			{
				const float wa = wz[a];
				const float* row = U_ptr + (size_t)(z0 + a) * NkV * (2 * NC);
				for (size_t j = 0; j < NkV * (2 * NC); ++j)
					Vtn[j] += wa * row[j];
			}
		}
	}

	const size_t totalAngles = (size_t)numTheta * numPhi;
	const unsigned int useThreads = ChooseThreads(totalAngles * ES_W, 120000, numThreads);
	vector<double> threadPmax(max(1u, useThreads), 0.0);

	auto evalAngles = [&](unsigned int tid, size_t begin, size_t end) {
		double localMax = 0.0;
		unsigned int tn = (unsigned int)(begin / numPhi);
		unsigned int pn = (unsigned int)(begin % numPhi);
		double sinT = sinTheta[tn];
		double cosT = cosTheta[tn];
		double k_sinT = k * sinT;
		double phase_z = k * cosT * dShift[2];
		const float* Vtn = &V_all[(size_t)tn * NkV * (2 * NC)];

		for (size_t idx = begin; idx < end; ++idx)
		{
			const double sinP = sinPhi[pn];
			const double cosP = cosPhi[pn];
			const double kx = k_sinT * cosP;
			const double ky = k_sinT * sinP;

			double kv;
			if (ny == 0)
				kv = ky;
			else if (MeshType == 0)
				kv = kx;
			else
				kv = kx * cosA0 + ky * sinA0;

			float S[2 * NC];
			Interp1DF<NC>(es, gV, Vtn, kv, S);

			const double psi0 = kx * dShift[0] + ky * dShift[1] + phase_z;
			AccumulateAngle(out, tn, pn, sinT, cosT, sinP, cosP, S,
			                scale * cos(psi0), scale * sin(psi0), localMax);

			if (++pn == numPhi)
			{
				pn = 0;
				if (++tn < numTheta)
				{
					sinT = sinTheta[tn];
					cosT = cosTheta[tn];
					k_sinT = k * sinT;
					phase_z = k * cosT * dShift[2];
					Vtn = &V_all[(size_t)tn * NkV * (2 * NC)];
				}
			}
		}
		threadPmax[tid] = localMax;
	};

	GetThreadPool().ParallelRange(totalAngles, useThreads, evalAngles);
	double P_max = 0.0;
	for (double v : threadPmax)
		if (v > P_max) P_max = v;
	return P_max;
}

// Stage B for 2D (kx, ky) interpolation (Cartesian ny==2 and Cylindrical ny==2)
template <int NC>
static double RunStageB_2DXY(const AxisGrid1D& gX, const AxisGrid1D& gY,
                             const vector<double>& U_double,
                             double k, const double dShift[3],
                             unsigned int numTheta, unsigned int numPhi,
                             const double* sinTheta, const double* cosTheta,
                             const double* sinPhi, const double* cosPhi,
                             const OutputAccumContext& out,
                             unsigned int numThreads)
{
	const ESKernel& es = GetESKernel();
	vector<float> U_f;
	const double scale = NormalizeToFloat(U_double, U_f);
	const float* U_ptr = U_f.data();

	const size_t totalAngles = (size_t)numTheta * numPhi;
	const unsigned int useThreads = ChooseThreads(totalAngles * ES_W * ES_W, 400000, numThreads);
	vector<double> threadPmax(max(1u, useThreads), 0.0);

	auto evalAngles = [&](unsigned int tid, size_t begin, size_t end) {
		double localMax = 0.0;
		unsigned int tn = (unsigned int)(begin / numPhi);
		unsigned int pn = (unsigned int)(begin % numPhi);
		double sinT = sinTheta[tn];
		double cosT = cosTheta[tn];
		double k_sinT = k * sinT;
		double phase_z = k * cosT * dShift[2];

		for (size_t idx = begin; idx < end; ++idx)
		{
			const double sinP = sinPhi[pn];
			const double cosP = cosPhi[pn];
			const double kx = k_sinT * cosP;
			const double ky = k_sinT * sinP;

			float S[2 * NC];
			Interp2DF<NC>(es, gX, gY, U_ptr, kx, ky, S);

			const double psi0 = kx * dShift[0] + ky * dShift[1] + phase_z;
			AccumulateAngle(out, tn, pn, sinT, cosT, sinP, cosP, S,
			                scale * cos(psi0), scale * sin(psi0), localMax);

			if (++pn == numPhi)
			{
				pn = 0;
				if (++tn < numTheta)
				{
					sinT = sinTheta[tn];
					cosT = cosTheta[tn];
					k_sinT = k * sinT;
					phase_z = k * cosT * dShift[2];
				}
			}
		}
		threadPmax[tid] = localMax;
	};

	GetThreadPool().ParallelRange(totalAngles, useThreads, evalAngles);
	double P_max = 0.0;
	for (double v : threadPmax)
		if (v > P_max) P_max = v;
	return P_max;
}

// Exact Z-factored path for ny==0 or ny==1 (Cartesian or Cylindrical)
template <int NC>
static double RunExactZFactored(unsigned int numP, unsigned int numPP,
                                const double* F_re, const double* F_im,
                                const double* zCoords, unsigned int numZ,
                                const double* vx, const double* vy, unsigned int numV,
                                bool zIsPP, double k, const double dShift[3],
                                unsigned int numTheta, unsigned int numPhi,
                                const double* sinTheta, const double* cosTheta,
                                const double* sinPhi, const double* cosPhi,
                                const OutputAccumContext& out,
                                unsigned int numThreads)
{
	vector<double> G_packed((size_t)numTheta * numV * (2 * NC));

	vector<double> B_re((size_t)numTheta * numZ), B_im((size_t)numTheta * numZ);
	for (unsigned int tn = 0; tn < numTheta; ++tn)
	{
		const double kz = k * cosTheta[tn];
		double* br = &B_re[(size_t)tn * numZ];
		double* bi = &B_im[(size_t)tn * numZ];
		for (unsigned int u = 0; u < numZ; ++u)
		{
			const double arg = kz * zCoords[u];
			br[u] = cos(arg);
			bi[u] = sin(arg);
		}
	}

	if (!zIsPP)
	{
		vector<double> G_re((size_t)numTheta * NC * numV);
		vector<double> G_im((size_t)numTheta * NC * numV);
		ComplexMatMul(numTheta, numZ, (size_t)NC * numV,
		              B_re.data(), B_im.data(),
		              F_re, F_im,
		              G_re.data(), G_im.data(), numThreads);

		for (unsigned int tn = 0; tn < numTheta; ++tn)
			for (int c = 0; c < NC; ++c)
			{
				const double* sr = &G_re[((size_t)tn * NC + c) * numV];
				const double* si = &G_im[((size_t)tn * NC + c) * numV];
				for (unsigned int v = 0; v < numV; ++v)
				{
					double* dst = &G_packed[((size_t)tn * numV + v) * (2 * NC) + 2 * c];
					dst[0] = sr[v];
					dst[1] = si[v];
				}
			}
	}
	else
	{
		vector<double> BT_re((size_t)numZ * numTheta), BT_im((size_t)numZ * numTheta);
		for (unsigned int tn = 0; tn < numTheta; ++tn)
			for (unsigned int u = 0; u < numZ; ++u)
			{
				BT_re[(size_t)u * numTheta + tn] = B_re[(size_t)tn * numZ + u];
				BT_im[(size_t)u * numTheta + tn] = B_im[(size_t)tn * numZ + u];
			}
		vector<double> G_re((size_t)numV * NC * numTheta);
		vector<double> G_im((size_t)numV * NC * numTheta);
		ComplexMatMul((size_t)numV * NC, numZ, numTheta,
		              F_re, F_im,
		              BT_re.data(), BT_im.data(),
		              G_re.data(), G_im.data(), numThreads);

		for (unsigned int v = 0; v < numV; ++v)
			for (int c = 0; c < NC; ++c)
			{
				const double* sr = &G_re[((size_t)v * NC + c) * numTheta];
				const double* si = &G_im[((size_t)v * NC + c) * numTheta];
				for (unsigned int tn = 0; tn < numTheta; ++tn)
				{
					double* dst = &G_packed[((size_t)tn * numV + v) * (2 * NC) + 2 * c];
					dst[0] = sr[tn];
					dst[1] = si[tn];
				}
			}
	}

	const size_t totalAngles = (size_t)numTheta * numPhi;
	const unsigned int useThreads = ChooseThreads(totalAngles * numV, 120000, numThreads);
	vector<double> threadPmax(max(1u, useThreads), 0.0);

	auto evalAngles = [&](unsigned int tid, size_t begin, size_t end) {
		double localMax = 0.0;
		for (size_t idx = begin; idx < end; ++idx)
		{
			const unsigned int tn = (unsigned int)(idx / numPhi);
			const unsigned int pn = (unsigned int)(idx % numPhi);
			const double sinT = sinTheta[tn];
			const double cosT = cosTheta[tn];
			const double sinP = sinPhi[pn];
			const double cosP = cosPhi[pn];
			const double kx = k * sinT * cosP;
			const double ky = k * sinT * sinP;
			const double kz = k * cosT;

			const double* Gtn = &G_packed[(size_t)tn * numV * (2 * NC)];
			double S[2 * NC] = {};
			for (unsigned int v = 0; v < numV; ++v)
			{
				const double arg = kx * vx[v] + ky * vy[v];
				const double er = cos(arg);
				const double ei = sin(arg);
				const double* gptr = Gtn + (size_t)v * (2 * NC);
				for (int c = 0; c < NC; ++c)
				{
					const double gr = gptr[2 * c + 0];
					const double gi = gptr[2 * c + 1];
					S[2 * c + 0] += er * gr - ei * gi;
					S[2 * c + 1] += er * gi + ei * gr;
				}
			}

			const double psi0 = kx * dShift[0] + ky * dShift[1] + kz * dShift[2];
			AccumulateAngle(out, tn, pn, sinT, cosT, sinP, cosP, S, cos(psi0), sin(psi0), localMax);
		}
		threadPmax[tid] = localMax;
	};

	GetThreadPool().ParallelRange(totalAngles, useThreads, evalAngles);
	double P_max = 0.0;
	for (double v : threadPmax)
		if (v > P_max) P_max = v;
	return P_max;
}

// Fast double-accumulated direct fallback (for tiny M, tiny surface, or k==0)
template <int NC>
static double RunDirect(unsigned int numP, unsigned int numPP,
                        const double* F_re, const double* F_im,
                        bool separable, const double* rP, const double* rPP, const double* rFull,
                        double k,
                        unsigned int numTheta, unsigned int numPhi,
                        const double* sinTheta, const double* cosTheta,
                        const double* sinPhi, const double* cosPhi,
                        const OutputAccumContext& out,
                        unsigned int numThreads)
{
	const size_t totalAngles = (size_t)numTheta * numPhi;
	const unsigned int useThreads = ChooseThreads(totalAngles * numP * numPP, 200000, numThreads);
	vector<double> threadPmax(max(1u, useThreads), 0.0);

	auto evalAngles = [&](unsigned int tid, size_t begin, size_t end) {
		double localMax = 0.0;
		vector<double> b_re(numPP), b_im(numPP);
		vector<double> a_re(numP), a_im(numP);

		for (size_t idx = begin; idx < end; ++idx)
		{
			const unsigned int tn = (unsigned int)(idx / numPhi);
			const unsigned int pn = (unsigned int)(idx % numPhi);
			const double sinT = sinTheta[tn];
			const double cosT = cosTheta[tn];
			const double sinP = sinPhi[pn];
			const double cosP = cosPhi[pn];
			const double kx = k * sinT * cosP;
			const double ky = k * sinT * sinP;
			const double kz = k * cosT;

			double S[2 * NC] = {};
			if (separable)
			{
				for (unsigned int p = 0; p < numP; ++p)
				{
					const double* rp = rP + 3 * p;
					const double arg = rp[0] * kx + rp[1] * ky + rp[2] * kz;
					a_re[p] = cos(arg);
					a_im[p] = sin(arg);
				}
				for (unsigned int q = 0; q < numPP; ++q)
				{
					const double* rq = rPP + 3 * q;
					const double arg = rq[0] * kx + rq[1] * ky + rq[2] * kz;
					b_re[q] = cos(arg);
					b_im[q] = sin(arg);
				}
				for (unsigned int p = 0; p < numP; ++p)
				{
					const double ar = a_re[p], ai = a_im[p];
					const double* fp_re = F_re + (size_t)p * NC * numPP;
					const double* fp_im = F_im + (size_t)p * NC * numPP;
					for (int c = 0; c < NC; ++c)
					{
						const double* fr = fp_re + (size_t)c * numPP;
						const double* fi = fp_im + (size_t)c * numPP;
						double sr = 0.0, si = 0.0;
						for (unsigned int q = 0; q < numPP; ++q)
						{
							sr += b_re[q] * fr[q] - b_im[q] * fi[q];
							si += b_re[q] * fi[q] + b_im[q] * fr[q];
						}
						S[2 * c + 0] += ar * sr - ai * si;
						S[2 * c + 1] += ar * si + ai * sr;
					}
				}
			}
			else
			{
				for (unsigned int p = 0; p < numP; ++p)
				{
					for (unsigned int q = 0; q < numPP; ++q)
					{
						const double* rp = rFull + 3 * ((size_t)p * numPP + q);
						const double arg = rp[0] * kx + rp[1] * ky + rp[2] * kz;
						b_re[q] = cos(arg);
						b_im[q] = sin(arg);
					}
					const double* fp_re = F_re + (size_t)p * NC * numPP;
					const double* fp_im = F_im + (size_t)p * NC * numPP;
					for (int c = 0; c < NC; ++c)
					{
						const double* fr = fp_re + (size_t)c * numPP;
						const double* fi = fp_im + (size_t)c * numPP;
						double sr = 0.0, si = 0.0;
						for (unsigned int q = 0; q < numPP; ++q)
						{
							sr += b_re[q] * fr[q] - b_im[q] * fi[q];
							si += b_re[q] * fi[q] + b_im[q] * fr[q];
						}
						S[2 * c + 0] += sr;
						S[2 * c + 1] += si;
					}
				}
			}

			AccumulateAngle(out, tn, pn, sinT, cosT, sinP, cosP, S, 1.0, 0.0, localMax);
		}
		threadPmax[tid] = localMax;
	};

	GetThreadPool().ParallelRange(totalAngles, useThreads, evalAngles);
	double P_max = 0.0;
	for (double v : threadPmax)
		if (v > P_max) P_max = v;
	return P_max;
}

} // anonymous namespace


void nf2ff_parallel_range(size_t count, unsigned int numThreads,
                          const function<void(unsigned int, size_t, size_t)>& fn)
{
	GetThreadPool().ParallelRange(count, numThreads, fn);
}


// Kept for header compatibility if CalcAngles is invoked directly
void nf2ff_calc::CalcAngles(const nf2ff_data &d, size_t begin, size_t end) const
{
	const unsigned int numPhi = m_numPhi;
	const unsigned int nQ = d.strideQ;

	vector<double> b_re(nQ, 0), b_im(nQ, 0);
	vector<complex<double>> a(d.numP);

	ArrayLib::ArrayIJ<complex<float>> &Nt = *d.Nt;
	ArrayLib::ArrayIJ<complex<float>> &Np = *d.Np;
	ArrayLib::ArrayIJ<complex<float>> &Lt = *d.Lt;
	ArrayLib::ArrayIJ<complex<float>> &Lp = *d.Lp;

	const size_t fstride = (size_t)d.numP * d.strideQ;

	for (size_t idx = begin; idx < end; ++idx)
	{
		unsigned int tn = (unsigned int)(idx / numPhi);
		unsigned int pn = (unsigned int)(idx % numPhi);
		double sinT = m_sinTheta[tn];
		double cosT = m_cosTheta[tn];
		double sinP = m_sinPhi[pn];
		double cosP = m_cosPhi[pn];
		double kdir[3] = {d.k * sinT * cosP, d.k * sinT * sinP, d.k * cosT};

		complex<double> S[6];
		if (d.separable)
		{
			for (unsigned int p = 0; p < d.numP; ++p)
			{
				const double* r = d.rP + 3 * p;
				a[p] = polar(1.0, r[0] * kdir[0] + r[1] * kdir[1] + r[2] * kdir[2]);
			}
			for (unsigned int q = 0; q < d.numPP; ++q)
			{
				const double* r = d.rPP + 3 * q;
				double arg = r[0] * kdir[0] + r[1] * kdir[1] + r[2] * kdir[2];
				b_re[q] = cos(arg);
				b_im[q] = sin(arg);
			}
			for (unsigned int p = 0; p < d.numP; ++p)
			{
				size_t off = (size_t)p * d.strideQ;
				for (unsigned int c = 0; c < d.numComp; ++c)
				{
					const float* fr = d.F_re + off + c * fstride;
					const float* fi = d.F_im + off + c * fstride;
					double re = 0.0, im = 0.0;
					for (unsigned int q = 0; q < d.numPP; ++q)
					{
						re += b_re[q] * fr[q] - b_im[q] * fi[q];
						im += b_re[q] * fi[q] + b_im[q] * fr[q];
					}
					S[c] += a[p] * complex<double>(re, im);
				}
			}
		}
		else
		{
			for (unsigned int p = 0; p < d.numP; ++p)
			{
				for (unsigned int q = 0; q < d.numPP; ++q)
				{
					const double* r = d.r + 3 * ((size_t)p * d.numPP + q);
					double arg = r[0] * kdir[0] + r[1] * kdir[1] + r[2] * kdir[2];
					b_re[q] = cos(arg);
					b_im[q] = sin(arg);
				}
				size_t off = (size_t)p * d.strideQ;
				for (unsigned int c = 0; c < d.numComp; ++c)
				{
					const float* fr = d.F_re + off + c * fstride;
					const float* fi = d.F_im + off + c * fstride;
					double re = 0.0, im = 0.0;
					for (unsigned int q = 0; q < d.numPP; ++q)
					{
						re += b_re[q] * fr[q] - b_im[q] * fi[q];
						im += b_re[q] * fi[q] + b_im[q] * fr[q];
					}
					S[c] += complex<double>(re, im);
				}
			}
		}

		complex<double> J[3], M[3];
		for (unsigned int c = 0; c < d.numComp; ++c)
		{
			if (d.comp[c] < 3)
				J[d.comp[c]] = S[c];
			else
				M[d.comp[c] - 3] = S[c];
		}

		Nt(tn, pn) = J[0] * cosT * cosP + J[1] * cosT * sinP - J[2] * sinT;
		Np(tn, pn) = J[1] * cosP - J[0] * sinP;
		Lt(tn, pn) = M[0] * cosT * cosP + M[1] * cosT * sinP - M[2] * sinT;
		Lp(tn, pn) = M[1] * cosP - M[0] * sinP;
	}
}


/***********************************************************************/


nf2ff_calc::nf2ff_calc(float freq, vector<float> theta, vector<float> phi, vector<float> center)
{
	m_freq = freq;
	m_permittivity = 1;
	m_permeability = 1;

	m_numTheta = theta.size();
	m_theta = new float[m_numTheta];
	m_sinTheta.resize(m_numTheta);
	m_cosTheta.resize(m_numTheta);
	for (size_t n=0;n<m_numTheta;++n)
	{
		m_theta[n]=theta.at(n);
		m_sinTheta[n] = sin((double)m_theta[n]);
		m_cosTheta[n] = cos((double)m_theta[n]);
	}

	m_numPhi = phi.size();
	m_phi = new float[m_numPhi];
	m_sinPhi.resize(m_numPhi);
	m_cosPhi.resize(m_numPhi);
	for (size_t n=0;n<m_numPhi;++n)
	{
		m_phi[n]=phi.at(n);
		m_sinPhi[n] = sin((double)m_phi[n]);
		m_cosPhi[n] = cos((double)m_phi[n]);
	}

	unsigned int numLines[2] = {m_numTheta, m_numPhi};
	m_E_theta = new ArrayLib::ArrayIJ<std::complex<double>>("E_theta", numLines);
	m_E_phi   = new ArrayLib::ArrayIJ<std::complex<double>>("E_phi"  , numLines);
	m_H_theta = new ArrayLib::ArrayIJ<std::complex<double>>("H_theta", numLines);
	m_H_phi   = new ArrayLib::ArrayIJ<std::complex<double>>("H_phi"  , numLines);
	m_P_rad   = new ArrayLib::ArrayIJ<double>("P_rad", numLines);

	if (center.size()==3)
	{
		m_centerCoord[0]=center.at(0);
		m_centerCoord[1]=center.at(1);
		m_centerCoord[2]=center.at(2);
	}
	else if (center.size()>0)
	{
		cerr << "nf2ff_calc::nf2ff_calc: Warning: Center coordinates error, ignoring!" << endl;
		m_centerCoord[0]=m_centerCoord[1]=m_centerCoord[2]=0.0;
	}
	else
		m_centerCoord[0]=m_centerCoord[1]=m_centerCoord[2]=0.0;

	m_radPower = 0;
	m_maxDir = 0;
	m_radius = 1;

	for (int n=0;n<3;++n)
	{
		m_MirrorType[n] = MIRROR_OFF;
		m_MirrorPos[n]  = 0.0;
	}
	m_numThreads = AvailableThreads();
}

nf2ff_calc::~nf2ff_calc()
{
	delete[] m_phi;
	m_phi = NULL;
	delete[] m_theta;
	m_theta = NULL;

	delete m_E_theta;
	m_E_theta = NULL;
	delete m_E_phi;
	m_E_phi = NULL;
	delete m_H_theta;
	m_H_theta = NULL;
	delete m_H_phi;
	m_H_phi = NULL;
	delete m_P_rad;
	m_P_rad = NULL;
}

int nf2ff_calc::GetNormalDir(unsigned int* numLines)
{
	int ny = -1;
	int nP,nPP;
	for (int n=0;n<3;++n)
	{
		nP = (n+1)%3;
		nPP = (n+2)%3;
		if ((numLines[n]==1) && (numLines[nP]>2) && (numLines[nPP]>2))
			ny=n;
	}
	return ny;
}

void nf2ff_calc::SetMirror(int type, int dir, float pos)
{
	if ((dir<0) || (dir>3))
	{
		cerr << "nf2ff_calc::SetMirror: Error, invalid direction!" << endl;
		return;
	}
	if ((type!=MIRROR_PEC) && (type!=MIRROR_PMC))
	{
		cerr << "nf2ff_calc::SetMirror: Error, invalid type!" << endl;
		return;
	}
	m_MirrorType[dir] = static_cast<MirrorType>(type);
	m_MirrorPos[dir] = pos;
}

bool nf2ff_calc::AddMirrorPlane(int n, float **lines, unsigned int* numLines, ArrayLib::ArrayNIJK<std::complex<float>> &E_field, ArrayLib::ArrayNIJK<std::complex<float>> &H_field, int MeshType)
{
	float E_factor[3] = {1,1,1};
	float H_factor[3] = {1,1,1};

	int nP  = (n+1)%3;
	int nPP = (n+2)%3;

	// mirror in ny direction
	for (unsigned int i=0;i<numLines[n];++i)
		lines[n][i] = 2.0*m_MirrorPos[n] - lines[n][i];
	if (m_MirrorType[n]==MIRROR_PEC)
	{
		H_factor[n]  =-1.0;
		E_factor[nP] =-1.0;
		E_factor[nPP]=-1.0;
	}
	else if (m_MirrorType[n]==MIRROR_PMC)
	{
		E_factor[n]  = -1.0;
		H_factor[nP] = -1.0;
		H_factor[nPP]= -1.0;
	}

	for (int d=0;d<3;++d)
		for (unsigned int i=0;i<numLines[0];++i)
			for (unsigned int j=0;j<numLines[1];++j)
				for (unsigned int k=0;k<numLines[2];++k)
				{
					E_field(d, i, j, k) *= E_factor[d];
					H_field(d, i, j, k) *= H_factor[d];
				}

	return this->AddSinglePlane(lines, numLines, E_field, H_field, MeshType);
}

bool nf2ff_calc::AddPlane(float **lines, unsigned int* numLines, ArrayLib::ArrayNIJK<std::complex<float>> &E_field, ArrayLib::ArrayNIJK<std::complex<float>> &H_field, int MeshType, bool closedAlpha)
{
	m_ClosedAlpha = closedAlpha;

	// Use a local copy of lines when mirrors are active so caller's lines stay read-only/thread-safe
	const bool hasMirror = (m_MirrorType[0] != MIRROR_OFF) || (m_MirrorType[1] != MIRROR_OFF) || (m_MirrorType[2] != MIRROR_OFF);
	vector<float> localBuf[3];
	float* localLines[3] = {lines[0], lines[1], lines[2]};
	if (hasMirror)
	{
		for (int d = 0; d < 3; ++d)
		{
			localBuf[d].assign(lines[d], lines[d] + numLines[d]);
			localLines[d] = localBuf[d].data();
		}
	}

	// the mirrored planes have the same shape, so only this one can fail
	if (!this->AddSinglePlane(localLines, numLines, E_field, H_field, MeshType))
		return false;

	if (hasMirror)
	{
		for (int n=0;n<3;++n)
		{
			int nP  = (n+1)%3;
			int nPP = (n+2)%3;
			// check if a single mirror plane is on
			if ((m_MirrorType[n]!=MIRROR_OFF) && (m_MirrorType[nP]==MIRROR_OFF) && (m_MirrorType[nPP]==MIRROR_OFF))
			{
				this->AddMirrorPlane(n, localLines, numLines, E_field, H_field, MeshType);
				break;
			}
			//check if two planes are on
			else if ((m_MirrorType[n]==MIRROR_OFF) && (m_MirrorType[nP]!=MIRROR_OFF) && (m_MirrorType[nPP]!=MIRROR_OFF))
			{
				this->AddMirrorPlane(nP, localLines, numLines, E_field, H_field, MeshType);
				this->AddMirrorPlane(nPP, localLines, numLines, E_field, H_field, MeshType);
				this->AddMirrorPlane(nP, localLines, numLines, E_field, H_field, MeshType);
				break;
			}
		}
		// check if all planes are on
		if ((m_MirrorType[0]!=MIRROR_OFF) && (m_MirrorType[1]!=MIRROR_OFF) && (m_MirrorType[2]!=MIRROR_OFF))
		{
			this->AddMirrorPlane(0, localLines, numLines, E_field, H_field, MeshType);
			this->AddMirrorPlane(1, localLines, numLines, E_field, H_field, MeshType);
			this->AddMirrorPlane(0, localLines, numLines, E_field, H_field, MeshType);
			this->AddMirrorPlane(2, localLines, numLines, E_field, H_field, MeshType);
			this->AddMirrorPlane(0, localLines, numLines, E_field, H_field, MeshType);
			this->AddMirrorPlane(1, localLines, numLines, E_field, H_field, MeshType);
			this->AddMirrorPlane(0, localLines, numLines, E_field, H_field, MeshType);
		}
	}

	//cleanup E- & H-Fields
	E_field.Reset();
	H_field.Reset();
	return true;
}

//! The width of the surface that belongs to each line: up to the middle between it and its neighbours
static vector<float> GetLineWidths(const float* lines, unsigned int numLines, bool closed)
{
	vector<float> width(numLines, 0);
	for (unsigned int n=0; n+1<numLines; ++n)
	{
		float delta = fabs(lines[n+1]-lines[n]);
		width[n]   += 0.5*delta;
		width[n+1] += 0.5*delta;
	}
	if (closed) // a full circle, with a cell between the last and the first line
	{
		float delta = 2*PI - fabs(lines[numLines-1]-lines[0]);
		width[0]          += 0.5*delta;
		width[numLines-1] += 0.5*delta;
	}
	return width;
}

bool nf2ff_calc::AddSinglePlane(float **lines, unsigned int* numLines, ArrayLib::ArrayNIJK<std::complex<float>> &E_field, ArrayLib::ArrayNIJK<std::complex<float>> &H_field, int MeshType)
{
	//find normal direction
	int ny = this->GetNormalDir(numLines);
	if (ny<0)
	{
		cerr << "nf2ff_calc::AddPlane: Error can't determine normal direction..." << endl;
		return false;
	}
	int nP  = (ny+1)%3;
	int nPP = (ny+2)%3;

	float normDir[3]= {0,0,0};
	if (lines[ny][0]>=m_centerCoord[ny])
		normDir[ny]=1;
	else
		normDir[ny]=-1;
	unsigned int pos[3];

	vector<float> edge_length_P  = GetLineWidths(lines[nP],  numLines[nP],  m_ClosedAlpha && (nP==1));
	vector<float> edge_length_PP = GetLineWidths(lines[nPP], numLines[nPP], m_ClosedAlpha && (nPP==1));

	//check for cylindrical mesh
	if (MeshType==1)
	{
		if (ny==0) //surface a-z
		{
			for (unsigned int n=0;n<numLines[nP];++n)
				edge_length_P[n]*=lines[0][0]; //angle-width * radius
		}
		else if (ny==2) //surface r-a
		{
			//calculate: area = delta_angle * delta_radius * center_radius
			for (unsigned int n=1;n<numLines[nP]-1;++n)
				edge_length_P[n]*=lines[nP][n];  //radius-width * center-radius
			edge_length_P[0]*=(lines[nP][0]+0.5*edge_length_P[0]);
			edge_length_P[numLines[nP]-1]*=(lines[nP][numLines[nP]-1]-0.5*edge_length_P[numLines[nP]-1]);
		}
	}

	// Preserve exact summation order of Poynting flux for m_radPower
	complex<double> power = 0;
	double area;
	for (pos[0]=0; pos[0]<numLines[0]; ++pos[0])
		for (pos[1]=0; pos[1]<numLines[1]; ++pos[1])
			for (pos[2]=0; pos[2]<numLines[2]; ++pos[2])
			{
				area = edge_length_P[pos[nP]]*edge_length_PP[pos[nPP]];
				power = (E_field(nP, pos[0], pos[1], pos[2])*conj(H_field(nPP, pos[0], pos[1], pos[2]))
						 - E_field(nPP, pos[0], pos[1], pos[2])*conj(H_field(nP, pos[0], pos[1], pos[2])));
				m_radPower += 0.5*area*real(power)*normDir[ny];
			}

	const unsigned int numP = numLines[nP];
	const unsigned int numPP = numLines[nPP];
	const double k = 2*PI*m_freq/C0*sqrt(m_permittivity*m_permeability);

	// current components that are not zero by construction
	unsigned int numComp = 0;
	int comp[6] = {};
	for (int c = 0; c < 6; ++c)
		if ((MeshType == 0 && c % 3 != ny) || (MeshType == 1 && (c % 3 != 2 || ny != 2)))
			comp[numComp++] = c;

	// Build area-weighted surface currents F_re/F_im stored as [p][c][q]
	const size_t numF = (size_t)numP * numComp * numPP;
	vector<double> F_re(numF), F_im(numF);
	pos[ny] = 0;
	for (unsigned int p = 0; p < numP; ++p)
	{
		pos[nP] = p;
		const float ep = edge_length_P[p];
		for (unsigned int q = 0; q < numPP; ++q)
		{
			pos[nPP] = q;
			complex<float> JM[6];
			JM[0] = normDir[1]*H_field(2, pos[0], pos[1], pos[2]) - normDir[2]*H_field(1, pos[0], pos[1], pos[2]);
			JM[1] = normDir[2]*H_field(0, pos[0], pos[1], pos[2]) - normDir[0]*H_field(2, pos[0], pos[1], pos[2]);
			JM[2] = normDir[0]*H_field(1, pos[0], pos[1], pos[2]) - normDir[1]*H_field(0, pos[0], pos[1], pos[2]);
			JM[3] = normDir[2]*E_field(1, pos[0], pos[1], pos[2]) - normDir[1]*E_field(2, pos[0], pos[1], pos[2]);
			JM[4] = normDir[0]*E_field(2, pos[0], pos[1], pos[2]) - normDir[2]*E_field(0, pos[0], pos[1], pos[2]);
			JM[5] = normDir[1]*E_field(0, pos[0], pos[1], pos[2]) - normDir[0]*E_field(1, pos[0], pos[1], pos[2]);
			if (MeshType == 1)
			{
				float cos_a = cos(lines[1][pos[1]]);
				float sin_a = sin(lines[1][pos[1]]);
				for (int m = 0; m < 6; m += 3)
				{
					complex<float> r = JM[m], a = JM[m + 1];
					JM[m]   = r * cos_a - a * sin_a;
					JM[m+1] = r * sin_a + a * cos_a;
				}
			}
			float pq_area = ep * edge_length_PP[q];
			for (unsigned int c = 0; c < numComp; ++c)
			{
				size_t idx = ((size_t)p * numComp + c) * numPP + q;
				F_re[idx] = (double)(pq_area * real(JM[comp[c]]));
				F_im[idx] = (double)(pq_area * imag(JM[comp[c]]));
			}
		}
	}

	// Setup fused far-field accumulation context (equations 8.23a/b and 8.24a/b)
	const float fk = (float)k;
	complex<float> factor(0, fk / 4.0 / PI / m_radius);
	complex<float> f_exp(0, -1 * fk * m_radius);
	factor *= exp(f_exp);
	const float fZ0 = Z0 * sqrt(m_permeability / m_permittivity);

	OutputAccumContext out;
	out.E_theta  = m_E_theta;
	out.E_phi    = m_E_phi;
	out.H_theta  = m_H_theta;
	out.H_phi    = m_H_phi;
	out.P_rad    = m_P_rad;
	out.fac_re   = factor.real();
	out.fac_im   = factor.imag();
	out.fZ0      = fZ0;
	out.inv_fZ0  = 1.0f / fZ0;
	out.inv_2fZ0 = 1.0 / (2.0 * (double)fZ0);
	out.numComp  = numComp;
	for (unsigned int c = 0; c < numComp; ++c)
		out.comp[c] = comp[c];

	double center[3] = {m_centerCoord[0], m_centerCoord[1], m_centerCoord[2]};
	if (MeshType == 1)
	{
		center[0] = m_centerCoord[0] * cos(m_centerCoord[1]);
		center[1] = m_centerCoord[0] * sin(m_centerCoord[1]);
	}

	const size_t totalAngles = (size_t)m_numTheta * m_numPhi;
	double P_max = 0.0;

	if (totalAngles == 0)
	{
		m_maxDir = 0.0;
		return true;
	}

	const bool isSeparable1D1D = (MeshType == 0) || (MeshType == 1 && ny == 1);
	if (isSeparable1D1D)
	{
		vector<double> cP(numP), cPP(numPP);
		for (unsigned int p = 0; p < numP; ++p)
			cP[p] = (double)lines[nP][p];
		for (unsigned int q = 0; q < numPP; ++q)
			cPP[q] = (double)lines[nPP][q];

		double midP = 0.0, HP = 0.0, midPP = 0.0, HPP = 0.0;
		int estNkP = EstimateAxisNk(cP.data(), numP, k, midP, HP);
		int estNkPP = EstimateAxisNk(cPP.data(), numPP, k, midPP, HPP);

		const double workDirect = (double)totalAngles * numP * numPP;
		const double workZFactor = (ny != 2)
			? ((double)m_numTheta * numP * numPP + (double)totalAngles * ((ny == 0) ? numP : numPP))
			: numeric_limits<double>::infinity();

		const bool kgridEligible = (k > 0.0) && (estNkP <= 4096) && (estNkPP <= 4096) &&
			((double)estNkP * estNkPP * 2.0 * numComp * sizeof(double) <= 64.0 * 1024.0 * 1024.0);
		double workKGrid = numeric_limits<double>::infinity();
		if (kgridEligible)
		{
			const double stageA = min((double)estNkP * numP * numPP + (double)estNkP * estNkPP * numPP,
			                          (double)estNkPP * numP * numPP + (double)estNkP * estNkPP * numP);
			const double stageB = (ny != 2)
				? (0.25 * ((double)m_numTheta * ((ny == 0) ? estNkP : estNkPP) * ES_W + (double)totalAngles * ES_W))
				: (0.25 * (double)totalAngles * (ES_W * ES_W + ES_W));
			workKGrid = stageA + stageB;
		}

		if (workKGrid < workDirect && workKGrid <= workZFactor)
		{
			AxisGrid1D gP = BuildAxisGrid1D(cP.data(), numP, k);
			AxisGrid1D gPP = BuildAxisGrid1D(cPP.data(), numPP, k);
			vector<double> U_packed;
			BuildSeparableU(numP, numPP, numComp, F_re.data(), F_im.data(), gP, gPP, U_packed, m_numThreads);

			double dShift[3] = {};
			double cosA0 = 1.0, sinA0 = 0.0;
			if (MeshType == 0)
			{
				dShift[ny]  = (double)lines[ny][0] - center[ny];
				dShift[nP]  = gP.c_mid - center[nP];
				dShift[nPP] = gPP.c_mid - center[nPP];
			}
			else
			{
				cosA0 = cos((double)lines[1][0]);
				sinA0 = sin((double)lines[1][0]);
				dShift[0] = gPP.c_mid * cosA0 - center[0];
				dShift[1] = gPP.c_mid * sinA0 - center[1];
				dShift[2] = gP.c_mid - center[2];
			}

			if (ny != 2)
			{
				if (numComp == 4)
					P_max = RunStageB_AxisZ<4>(gP, gPP, U_packed, ny, MeshType, cosA0, sinA0,
					                           k, dShift, m_numTheta, m_numPhi,
					                           m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
					                           out, m_numThreads);
				else
					P_max = RunStageB_AxisZ<6>(gP, gPP, U_packed, ny, MeshType, cosA0, sinA0,
					                           k, dShift, m_numTheta, m_numPhi,
					                           m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
					                           out, m_numThreads);
			}
			else
			{
				P_max = RunStageB_2DXY<4>(gP, gPP, U_packed, k, dShift,
				                          m_numTheta, m_numPhi,
				                          m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
				                          out, m_numThreads);
			}
		}
		else if (workZFactor < workDirect)
		{
			const bool zIsPP = (ny == 0);
			const unsigned int numZ = zIsPP ? numPP : numP;
			const unsigned int numV = zIsPP ? numP : numPP;
			vector<double> zCoords(numZ), vx(numV, 0.0), vy(numV, 0.0);
			double dShift[3] = {-center[0], -center[1], -center[2]};
			if (MeshType == 0)
			{
				dShift[ny] = (double)lines[ny][0] - center[ny];
				if (ny == 0)
				{
					for (unsigned int u = 0; u < numZ; ++u) zCoords[u] = (double)lines[2][u];
					for (unsigned int v = 0; v < numV; ++v) vy[v] = (double)lines[1][v];
				}
				else
				{
					for (unsigned int u = 0; u < numZ; ++u) zCoords[u] = (double)lines[2][u];
					for (unsigned int v = 0; v < numV; ++v) vx[v] = (double)lines[0][v];
				}
			}
			else
			{
				const double cosA0 = cos((double)lines[1][0]);
				const double sinA0 = sin((double)lines[1][0]);
				for (unsigned int u = 0; u < numZ; ++u) zCoords[u] = (double)lines[2][u];
				for (unsigned int v = 0; v < numV; ++v)
				{
					vx[v] = (double)lines[0][v] * cosA0;
					vy[v] = (double)lines[0][v] * sinA0;
				}
			}
			if (numComp == 4)
				P_max = RunExactZFactored<4>(numP, numPP, F_re.data(), F_im.data(),
				                             zCoords.data(), numZ, vx.data(), vy.data(), numV,
				                             zIsPP, k, dShift, m_numTheta, m_numPhi,
				                             m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
				                             out, m_numThreads);
			else
				P_max = RunExactZFactored<6>(numP, numPP, F_re.data(), F_im.data(),
				                             zCoords.data(), numZ, vx.data(), vy.data(), numV,
				                             zIsPP, k, dShift, m_numTheta, m_numPhi,
				                             m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
				                             out, m_numThreads);
		}
		else
		{
			vector<double> rP(3 * numP, 0.0), rPP(3 * numPP, 0.0);
			for (unsigned int p = 0; p < numP; ++p)
			{
				double* v = &rP[3 * p];
				if (MeshType == 0)
				{
					v[ny]  = (double)lines[ny][0] - center[ny];
					v[nP]  = (double)lines[nP][p] - center[nP];
					v[nPP] = -center[nPP];
				}
				else
				{
					v[0] = -center[0];
					v[1] = -center[1];
					v[2] = (double)lines[2][p] - center[2];
				}
			}
			for (unsigned int q = 0; q < numPP; ++q)
			{
				double* v = &rPP[3 * q];
				if (MeshType == 0)
					v[nPP] = (double)lines[nPP][q];
				else
				{
					v[0] = (double)lines[0][q] * cos((double)lines[1][0]);
					v[1] = (double)lines[0][q] * sin((double)lines[1][0]);
				}
			}
			if (numComp == 4)
				P_max = RunDirect<4>(numP, numPP, F_re.data(), F_im.data(),
				                     true, rP.data(), rPP.data(), nullptr, k,
				                     m_numTheta, m_numPhi,
				                     m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
				                     out, m_numThreads);
			else
				P_max = RunDirect<6>(numP, numPP, F_re.data(), F_im.data(),
				                     true, rP.data(), rPP.data(), nullptr, k,
				                     m_numTheta, m_numPhi,
				                     m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
				                     out, m_numThreads);
		}
	}
	else if (MeshType == 1 && ny == 0)
	{
		if (m_numPhi >= 2)
		{
			vector<double> zCoords(numPP), vx(numP), vy(numP);
			for (unsigned int q = 0; q < numPP; ++q)
				zCoords[q] = (double)lines[2][q];
			const double rho0 = (double)lines[0][0];
			for (unsigned int p = 0; p < numP; ++p)
			{
				vx[p] = rho0 * cos((double)lines[1][p]);
				vy[p] = rho0 * sin((double)lines[1][p]);
			}
			double dShift[3] = {-center[0], -center[1], -center[2]};
			P_max = RunExactZFactored<6>(numP, numPP, F_re.data(), F_im.data(),
			                             zCoords.data(), numPP, vx.data(), vy.data(), numP,
			                             true, k, dShift, m_numTheta, m_numPhi,
			                             m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
			                             out, m_numThreads);
		}
		else
		{
			vector<double> rP(3 * numP, 0.0), rPP(3 * numPP, 0.0);
			const double rho0 = (double)lines[0][0];
			for (unsigned int p = 0; p < numP; ++p)
			{
				rP[3 * p + 0] = rho0 * cos((double)lines[1][p]) - center[0];
				rP[3 * p + 1] = rho0 * sin((double)lines[1][p]) - center[1];
				rP[3 * p + 2] = -center[2];
			}
			for (unsigned int q = 0; q < numPP; ++q)
				rPP[3 * q + 2] = (double)lines[2][q];
			P_max = RunDirect<6>(numP, numPP, F_re.data(), F_im.data(),
			                     true, rP.data(), rPP.data(), nullptr, k,
			                     m_numTheta, m_numPhi,
			                     m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
			                     out, m_numThreads);
		}
	}
	else
	{
		// Cylindrical r-alpha surface (ny == 2, constant z0, non-separable, numComp = 4)
		vector<double> xPos((size_t)numP * numPP), yPos((size_t)numP * numPP);
		vector<double> cosA(numPP), sinA(numPP);
		for (unsigned int q = 0; q < numPP; ++q)
		{
			cosA[q] = cos((double)lines[1][q]);
			sinA[q] = sin((double)lines[1][q]);
		}
		double xmin = numeric_limits<double>::infinity(), xmax = -xmin;
		double ymin = xmin, ymax = -ymin;
		for (unsigned int p = 0; p < numP; ++p)
		{
			const double rp = (double)lines[0][p];
			for (unsigned int q = 0; q < numPP; ++q)
			{
				const double xp = rp * cosA[q];
				const double yp = rp * sinA[q];
				xPos[(size_t)p * numPP + q] = xp;
				yPos[(size_t)p * numPP + q] = yp;
				if (xp < xmin) xmin = xp;
				if (xp > xmax) xmax = xp;
				if (yp < ymin) ymin = yp;
				if (yp > ymax) ymax = yp;
			}
		}

		const double mx = 0.5 * (xmin + xmax), Hx = 0.5 * (xmax - xmin);
		const double my = 0.5 * (ymin + ymax), Hy = 0.5 * (ymax - ymin);
		double dkx = (Hx > 0.0) ? (PI / (ES_SIGMA * Hx)) : 1.0;
		double dky = (Hy > 0.0) ? (PI / (ES_SIGMA * Hy)) : 1.0;
		int mxMin = (Hx > 0.0 && k > 0.0) ? ((int)floor(-k / dkx) - ES_W / 2 - 2) : 0;
		int mxMax = (Hx > 0.0 && k > 0.0) ? ((int)ceil(k / dkx) + ES_W / 2 + 2) : 0;
		int myMin = (Hy > 0.0 && k > 0.0) ? ((int)floor(-k / dky) - ES_W / 2 - 2) : 0;
		int myMax = (Hy > 0.0 && k > 0.0) ? ((int)ceil(k / dky) + ES_W / 2 + 2) : 0;
		const int NkX = mxMax - mxMin + 1;
		const int NkY = myMax - myMin + 1;

		const double workDirect = (double)totalAngles * numP * numPP;
		const double workKGrid = (double)NkX * NkY * numP * numPP + 0.25 * (double)totalAngles * (ES_W * ES_W + ES_W);
		const bool useKGrid = (k > 0.0 && Hx > 0.0 && Hy > 0.0 && NkX <= 256 && NkY <= 256 && workKGrid < workDirect);

		if (useKGrid)
		{
			AxisGrid1D gX, gY;
			gX.c_mid = mx; gX.H = Hx; gX.dk = dkx; gX.inv_dk = 1.0 / dkx; gX.Nk = NkX; gX.k0 = mxMin * dkx; gX.trivial = false;
			gY.c_mid = my; gY.H = Hy; gY.dk = dky; gY.inv_dk = 1.0 / dky; gY.Nk = NkY; gY.k0 = myMin * dky; gY.trivial = false;

			const ESKernel& es = GetESKernel();
			vector<double> Fdec((size_t)numPP * numP * 8);
			for (unsigned int p = 0; p < numP; ++p)
			{
				for (unsigned int q = 0; q < numPP; ++q)
				{
					const double xt = xPos[(size_t)p * numPP + q] - mx;
					const double yt = yPos[(size_t)p * numPP + q] - my;
					const double w = es.InvPhiHatOverDk(dkx, xt) * es.InvPhiHatOverDk(dky, yt);
					double* dst = &Fdec[((size_t)q * numP + p) * 8];
					for (unsigned int c = 0; c < 4; ++c)
					{
						const size_t srcIdx = ((size_t)p * 4 + c) * numPP + q;
						dst[2 * c + 0] = F_re[srcIdx] * w;
						dst[2 * c + 1] = F_im[srcIdx] * w;
					}
				}
			}

			vector<double> rCoords(numP);
			for (unsigned int p = 0; p < numP; ++p)
				rCoords[p] = (double)lines[0][p];

			const size_t totalGrid = (size_t)NkX * NkY;
			vector<double> U_packed(totalGrid * 8, 0.0);

			auto evalGrid = [&](unsigned int, size_t begin, size_t end) {
				for (size_t idx = begin; idx < end; ++idx)
				{
					const int ix = (int)(idx / NkY);
					const int iy = (int)(idx % NkY);
					const double kx = gX.k0 + ix * gX.dk;
					const double ky = gY.k0 + iy * gY.dk;
					const double basePhase = -(kx * mx + ky * my);
					const double br = cos(basePhase), bi = sin(basePhase);
					double acc[8] = {};
					for (unsigned int q = 0; q < numPP; ++q)
					{
						const double kr = kx * cosA[q] + ky * sinA[q];
						const double* fq = &Fdec[(size_t)q * numP * 8];
						for (unsigned int p = 0; p < numP; ++p)
						{
							const double arg = kr * rCoords[p];
							const double er = cos(arg), ei = sin(arg);
							const double* fp = fq + (size_t)p * 8;
							for (int c = 0; c < 4; ++c)
							{
								const double fr = fp[2 * c + 0], fi = fp[2 * c + 1];
								acc[2 * c + 0] += er * fr - ei * fi;
								acc[2 * c + 1] += er * fi + ei * fr;
							}
						}
					}
					double* dst = &U_packed[idx * 8];
					for (int c = 0; c < 4; ++c)
					{
						dst[2 * c + 0] = acc[2 * c + 0] * br - acc[2 * c + 1] * bi;
						dst[2 * c + 1] = acc[2 * c + 0] * bi + acc[2 * c + 1] * br;
					}
				}
			};

			const unsigned int gridThreads = ChooseThreads(totalGrid * numP * numPP, 200000, m_numThreads);
			GetThreadPool().ParallelRange(totalGrid, gridThreads, evalGrid);

			double dShift[3] = {mx - center[0], my - center[1], (double)lines[2][0] - center[2]};
			P_max = RunStageB_2DXY<4>(gX, gY, U_packed, k, dShift,
			                          m_numTheta, m_numPhi,
			                          m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
			                          out, m_numThreads);
		}
		else
		{
			vector<double> rFull(3 * (size_t)numP * numPP);
			for (unsigned int p = 0; p < numP; ++p)
				for (unsigned int q = 0; q < numPP; ++q)
				{
					double* v = &rFull[3 * ((size_t)p * numPP + q)];
					v[0] = xPos[(size_t)p * numPP + q] - center[0];
					v[1] = yPos[(size_t)p * numPP + q] - center[1];
					v[2] = (double)lines[2][0] - center[2];
				}
			P_max = RunDirect<4>(numP, numPP, F_re.data(), F_im.data(),
			                     false, nullptr, nullptr, rFull.data(), k,
			                     m_numTheta, m_numPhi,
			                     m_sinTheta.data(), m_cosTheta.data(), m_sinPhi.data(), m_cosPhi.data(),
			                     out, m_numThreads);
		}
	}

	// Maximum directivity (unitless) across sampled angles theta and phi
	// P_max (W/m^2), m_radPower (W), m_radius (m)
	m_maxDir = P_max * (4 * PI * m_radius * m_radius / m_radPower);

	return true;
}
