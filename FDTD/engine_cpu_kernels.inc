/*
*	Copyright (C) 2026 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

// The update kernels of Engine_CPU, included once per instruction set into
// the namespace ENGINE_CPU_NAMESPACE (engine_cpu_kernels*.cpp). Only static
// functions and the two entry points: nothing here may be shared with the
// other instruction sets through the linker (see engine_cpu_kernel.h).
//
// Per line of the fast axis in the box and per component, the runs of the
// line clipped to the box. The curl of a cell reads A and B at k and at
// k+dA, k+dB: the neighbours below for a voltage, above for a current; along
// the fast axis the offset is 1.

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define OPENEMS_CPU_HAS_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define OPENEMS_CPU_HAS_AVX2_INTRIN 1
#endif

namespace ENGINE_CPU_NAMESPACE
{

static inline unsigned int Max(unsigned int a, unsigned int b) {return a>b ? a : b;}
static inline unsigned int Min(unsigned int a, unsigned int b) {return a<b ? a : b;}

#ifndef ENGINE_CPU_NOINLINE
#if defined(__GNUC__)
#define ENGINE_CPU_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define ENGINE_CPU_NOINLINE __declspec(noinline)
#else
#define ENGINE_CPU_NOINLINE
#endif
#endif

//! the DISP class, apart so that UpdateRun() stays small enough to be inlined into the loops of the other classes
static ENGINE_CPU_NOINLINE void UpdateRunDisp(const CellModel_Run& run, const CellModel_Set& set, float a, unsigned int k0, unsigned int k1,
                                              float* __restrict X, const float* __restrict A, const float* __restrict B,
                                              ptrdiff_t dA, ptrdiff_t dB, const Engine_CPU_Kernel::Component& c)
{
	const float vv = set.vv;
	const float* __restrict gf = c.gf;
	// the extensions' passes in one, per chunk of cells: the Drude/Lorentz ADE currents and the
	// Debye pole states from the old field, the main update, the Debye solve for the new field and
	// the rest of its pole states, the Drude/Lorentz apply pass (X -= J)
	const ptrdiff_t len = (ptrdiff_t)run.stop - (ptrdiff_t)run.start;
	const CellModel_Pole* P = c.poles + set.offset;
	const CellModel_Pole* D = P + set.nl;
	float* const S = c.state + ((ptrdiff_t)run.u - (ptrdiff_t)run.start);
	const unsigned int CHUNK = 64;
	float pre[CHUNK];
	for (unsigned int c0=k0; c0<k1; c0+=CHUNK)
	{
		const unsigned int c1 = Min(c0+CHUNK, k1);
		float* s = S;
		for (unsigned int p=0; p<set.nl; ++p)
		{
			const float ki = P[p].k_int, ke = P[p].k_ext, kl = P[p].k_lor;
			float* __restrict J = s;
			s += len;
			if (kl!=0)
			{
				float* __restrict L = s;
				s += len;
				for (unsigned int k=c0; k<c1; ++k)
				{
					L[k] += kl*J[k];
					J[k] = J[k]*ki + ke*(X[k] - L[k]);
				}
			}
			else
				for (unsigned int k=c0; k<c1; ++k)
					J[k] = J[k]*ki + ke*X[k];
		}
		float* const Wd = s;
		if (set.nd>0)
		{
			for (unsigned int k=c0; k<c1; ++k)
				pre[k-c0] = 0;
			for (unsigned int p=0; p<set.nd; ++p)
			{
				const float kr = D[p].k_int, kd = D[p].k_ext;
				float* __restrict W = Wd + p*len;
				for (unsigned int k=c0; k<c1; ++k)
				{
					const float w = kr*W[k] + kd*X[k];
					pre[k-c0] += w - W[k];
					W[k] = w;
				}
			}
		}
		for (unsigned int k=c0; k<c1; ++k)
			X[k] = vv*X[k] + a*gf[k]*(A[k] - A[k+dA] - B[k] + B[k+dB]);
		if (set.nd>0)
		{
			const float share = set.share;
			for (unsigned int k=c0; k<c1; ++k)
			{
				const float y = X[k] - pre[k-c0];
				X[k] = y - share*y;
			}
			for (unsigned int p=0; p<set.nd; ++p)
			{
				const float kd = D[p].k_ext;
				float* __restrict W = Wd + p*len;
				for (unsigned int k=c0; k<c1; ++k)
					W[k] += kd*X[k];
			}
		}
		s = S;
		for (unsigned int p=0; p<set.nl; ++p)
		{
			const float* __restrict J = s;
			s += (P[p].k_lor!=0) ? 2*len : len;
			for (unsigned int k=c0; k<c1; ++k)
				X[k] -= J[k];
		}
	}
}

//! the UPML_PROFILE class: a UPML run whose coefficients change along it (a PML normal to the fast axis), per cell from its profile
static ENGINE_CPU_NOINLINE void UpdateRunProfile(const CellModel_Run& run, const CellModel_Set& set, float slow, unsigned int k0, unsigned int k1,
                                                 float* __restrict X, const float* __restrict A, const float* __restrict B,
                                                 ptrdiff_t dA, ptrdiff_t dB, const Engine_CPU_Kernel::Component& c)
{
	const ptrdiff_t p0 = (ptrdiff_t)set.offset - (ptrdiff_t)run.start;
	const float* __restrict m   = c.profile[0] + p0;
	const float* __restrict vv  = c.profile[1] + p0;
	const float* __restrict uvv = c.profile[2] + p0;
	const float* __restrict ufo = c.profile[3] + p0;
	const float* __restrict ufn = c.profile[4] + p0;
	const float* __restrict gf = c.gf;
	float* __restrict F = c.state + ((ptrdiff_t)run.u - (ptrdiff_t)run.start);
	for (unsigned int k=k0; k<k1; ++k)
	{
		const float Fn = vv[k]*F[k] + slow*m[k]*gf[k]*(A[k] - A[k+dA] - B[k] + B[k+dB]);
		X[k] = uvv[k]*X[k] - ufo[k]*F[k] + ufn[k]*Fn;
		F[k] = Fn;
	}
}

//! the cells [k0, k1) of a run, with the coefficients of its set; a = m times the slow geometry factors
static inline void UpdateRun(const CellModel_Run& run, const CellModel_Set& set, float a, unsigned int k0, unsigned int k1,
                             float* __restrict X, const float* __restrict A, const float* __restrict B,
                             ptrdiff_t dA, ptrdiff_t dB, const Engine_CPU_Kernel::Component& c)
{
	const float vv = set.vv;
	const float* __restrict gf = c.gf;
	const bool uniGf = c.gfUniform;
	const float ag = uniGf ? (a * c.gfConst) : a;
	switch (set.cls)
	{
	case CellModel_Set::ZERO:
		for (unsigned int k=k0; k<k1; ++k)
			X[k] = 0;
		break;
	case CellModel_Set::LOSSLESS:
		if (uniGf)
			for (unsigned int k=k0; k<k1; ++k)
				X[k] += ag*(A[k] - A[k+dA] - B[k] + B[k+dB]);
		else
			for (unsigned int k=k0; k<k1; ++k)
				X[k] += a*gf[k]*(A[k] - A[k+dA] - B[k] + B[k+dB]);
		break;
	case CellModel_Set::LOSSY:
		if (uniGf)
			for (unsigned int k=k0; k<k1; ++k)
				X[k] = vv*X[k] + ag*(A[k] - A[k+dA] - B[k] + B[k+dB]);
		else
			for (unsigned int k=k0; k<k1; ++k)
				X[k] = vv*X[k] + a*gf[k]*(A[k] - A[k+dA] - B[k] + B[k+dB]);
		break;
	case CellModel_Set::UPML:
	{
		// the extension's pre pass, the main update on the flux and its post pass in one
		const ptrdiff_t j0 = (ptrdiff_t)run.u - (ptrdiff_t)run.start;
		const float uvv = set.uvv, ufo = set.ufo, ufn = set.ufn;
		float* __restrict F = c.state + j0;
		if (uniGf)
			for (unsigned int k=k0; k<k1; ++k)
			{
				const float Fn = vv*F[k] + ag*(A[k] - A[k+dA] - B[k] + B[k+dB]);
				X[k] = uvv*X[k] - ufo*F[k] + ufn*Fn;
				F[k] = Fn;
			}
		else
			for (unsigned int k=k0; k<k1; ++k)
			{
				const float Fn = vv*F[k] + a*gf[k]*(A[k] - A[k+dA] - B[k] + B[k+dB]);
				X[k] = uvv*X[k] - ufo*F[k] + ufn*Fn;
				F[k] = Fn;
			}
		break;
	}
	case CellModel_Set::DISP:
		UpdateRunDisp(run, set, a, k0, k1, X, A, B, dA, dB, c);
		break;
	case CellModel_Set::UPML_PROFILE:
		UpdateRunProfile(run, set, a, k0, k1, X, A, B, dA, dB, c);   // its m is 1: a is the slow factor
		break;
	}
}

//! Update all 3 voltage components simultaneously on [fk0, fk1) along fast axis z (F==2), fk0 >= 1
template <bool Lossy, bool UniformGf>
static inline void UpdateVoltagesFusedZ(unsigned int fk0, unsigned int fk1,
                                        float* __restrict V0, float* __restrict V1, float* __restrict V2,
                                        const float* __restrict I0, const float* __restrict I1, const float* __restrict I2,
                                        ptrdiff_t d0, ptrdiff_t d1,
                                        const Engine_CPU_Kernel::FastLine& fl,
                                        const float* __restrict gf0, const float* __restrict gf1, const float* __restrict gf2)
{
	const float a0 = fl.a[0], a1 = fl.a[1], a2 = fl.a[2];
	const float vv0 = fl.vv[0], vv1 = fl.vv[1], vv2 = fl.vv[2];
	const float* __restrict I0_d1 = I0 + d1;
	const float* __restrict I2_d1 = I2 + d1;
	const float* __restrict I1_d0 = I1 + d0;
	const float* __restrict I2_d0 = I2 + d0;
	unsigned int k = fk0;
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		const float32x4_t va0 = vdupq_n_f32(a0), va1 = vdupq_n_f32(a1), va2 = vdupq_n_f32(a2);
		const float32x4_t vvv0 = vdupq_n_f32(vv0), vvv1 = vdupq_n_f32(vv1), vvv2 = vdupq_n_f32(vv2);
		float32x4_t i0_prev = vdupq_n_f32(I0[k - 1]);
		float32x4_t i1_prev = vdupq_n_f32(I1[k - 1]);
		for (; k + 4 <= fk1; k += 4)
		{
			const float32x4_t i0c = vld1q_f32(I0 + k);
			const float32x4_t i1c = vld1q_f32(I1 + k);
			const float32x4_t i2c = vld1q_f32(I2 + k);
			const float32x4_t i0_zm = vextq_f32(i0_prev, i0c, 3);
			const float32x4_t i1_zm = vextq_f32(i1_prev, i1c, 3);
			i0_prev = i0c;
			i1_prev = i1c;
			const float32x4_t i2_ym = vld1q_f32(I2_d1 + k);
			const float32x4_t i0_ym = vld1q_f32(I0_d1 + k);
			const float32x4_t i2_xm = vld1q_f32(I2_d0 + k);
			const float32x4_t i1_xm = vld1q_f32(I1_d0 + k);

			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, i2_ym), i1c), i1_zm);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), i2_xm);
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, i1_xm), i0c), i0_ym);

			const float32x4_t ag0 = UniformGf ? va0 : vmulq_f32(va0, vld1q_f32(gf0 + k));
			const float32x4_t ag1 = UniformGf ? va1 : vmulq_f32(va1, vld1q_f32(gf1 + k));
			const float32x4_t ag2 = UniformGf ? va2 : vmulq_f32(va2, vld1q_f32(gf2 + k));

			float32x4_t r0 = vld1q_f32(V0 + k);
			float32x4_t r1 = vld1q_f32(V1 + k);
			float32x4_t r2 = vld1q_f32(V2 + k);
			if (Lossy)
			{
				r0 = vmulq_f32(vvv0, r0);
				r1 = vmulq_f32(vvv1, r1);
				r2 = vmulq_f32(vvv2, r2);
			}
			vst1q_f32(V0 + k, vaddq_f32(r0, vmulq_f32(ag0, c0)));
			vst1q_f32(V1 + k, vaddq_f32(r1, vmulq_f32(ag1, c1)));
			vst1q_f32(V2 + k, vaddq_f32(r2, vmulq_f32(ag2, c2)));
		}
	}
#elif defined(OPENEMS_CPU_HAS_AVX2_INTRIN)
	if (k + 8 <= fk1)
	{
		const __m256 va0 = _mm256_set1_ps(a0), va1 = _mm256_set1_ps(a1), va2 = _mm256_set1_ps(a2);
		const __m256 vvv0 = _mm256_set1_ps(vv0), vvv1 = _mm256_set1_ps(vv1), vvv2 = _mm256_set1_ps(vv2);
		for (; k + 8 <= fk1; k += 8)
		{
			const __m256 i0c = _mm256_loadu_ps(I0 + k);
			const __m256 i1c = _mm256_loadu_ps(I1 + k);
			const __m256 i2c = _mm256_loadu_ps(I2 + k);
			const __m256 i0_zm = _mm256_loadu_ps(I0 + k - 1);
			const __m256 i1_zm = _mm256_loadu_ps(I1 + k - 1);
			const __m256 i2_ym = _mm256_loadu_ps(I2_d1 + k);
			const __m256 i0_ym = _mm256_loadu_ps(I0_d1 + k);
			const __m256 i2_xm = _mm256_loadu_ps(I2_d0 + k);
			const __m256 i1_xm = _mm256_loadu_ps(I1_d0 + k);

			const __m256 c0 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(i2c, i2_ym), i1c), i1_zm);
			const __m256 c1 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(i0c, i0_zm), i2c), i2_xm);
			const __m256 c2 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(i1c, i1_xm), i0c), i0_ym);

			const __m256 ag0 = UniformGf ? va0 : _mm256_mul_ps(va0, _mm256_loadu_ps(gf0 + k));
			const __m256 ag1 = UniformGf ? va1 : _mm256_mul_ps(va1, _mm256_loadu_ps(gf1 + k));
			const __m256 ag2 = UniformGf ? va2 : _mm256_mul_ps(va2, _mm256_loadu_ps(gf2 + k));

			__m256 r0 = _mm256_loadu_ps(V0 + k);
			__m256 r1 = _mm256_loadu_ps(V1 + k);
			__m256 r2 = _mm256_loadu_ps(V2 + k);
			if (Lossy)
			{
				r0 = _mm256_mul_ps(vvv0, r0);
				r1 = _mm256_mul_ps(vvv1, r1);
				r2 = _mm256_mul_ps(vvv2, r2);
			}
			_mm256_storeu_ps(V0 + k, _mm256_fmadd_ps(ag0, c0, r0));
			_mm256_storeu_ps(V1 + k, _mm256_fmadd_ps(ag1, c1, r1));
			_mm256_storeu_ps(V2 + k, _mm256_fmadd_ps(ag2, c2, r2));
		}
	}
#endif
	for (; k < fk1; ++k)
	{
		const float i0c = I0[k], i1c = I1[k], i2c = I2[k];
		const float c0 = ((i2c - I2_d1[k]) - i1c) + I1[k - 1];
		const float c1 = ((i0c - I0[k - 1]) - i2c) + I2_d0[k];
		const float c2 = ((i1c - I1_d0[k]) - i0c) + I0_d1[k];
		const float ag0 = UniformGf ? a0 : (a0 * gf0[k]);
		const float ag1 = UniformGf ? a1 : (a1 * gf1[k]);
		const float ag2 = UniformGf ? a2 : (a2 * gf2[k]);
		if (Lossy)
		{
			V0[k] = vv0 * V0[k] + ag0 * c0;
			V1[k] = vv1 * V1[k] + ag1 * c1;
			V2[k] = vv2 * V2[k] + ag2 * c2;
		}
		else
		{
			V0[k] += ag0 * c0;
			V1[k] += ag1 * c1;
			V2[k] += ag2 * c2;
		}
	}
}

//! Update all 3 current components simultaneously on [fk0, fk1) along fast axis z (F==2), fk1 <= numLines[2]-1
template <bool Lossy, bool UniformGf>
static inline void UpdateCurrentsFusedZ(unsigned int fk0, unsigned int fk1,
                                        float* __restrict I0, float* __restrict I1, float* __restrict I2,
                                        const float* __restrict V0, const float* __restrict V1, const float* __restrict V2,
                                        ptrdiff_t d0, ptrdiff_t d1,
                                        const Engine_CPU_Kernel::FastLine& fl,
                                        const float* __restrict gf0, const float* __restrict gf1, const float* __restrict gf2)
{
	const float a0 = fl.a[0], a1 = fl.a[1], a2 = fl.a[2];
	const float vv0 = fl.vv[0], vv1 = fl.vv[1], vv2 = fl.vv[2];
	const float* __restrict V0_d1 = V0 + d1;
	const float* __restrict V2_d1 = V2 + d1;
	const float* __restrict V1_d0 = V1 + d0;
	const float* __restrict V2_d0 = V2 + d0;
	unsigned int k = fk0;
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 8 <= fk1)
	{
		const float32x4_t va0 = vdupq_n_f32(a0), va1 = vdupq_n_f32(a1), va2 = vdupq_n_f32(a2);
		const float32x4_t vvv0 = vdupq_n_f32(vv0), vvv1 = vdupq_n_f32(vv1), vvv2 = vdupq_n_f32(vv2);
		float32x4_t v0c = vld1q_f32(V0 + k);
		float32x4_t v1c = vld1q_f32(V1 + k);
		for (; k + 8 <= fk1; k += 4)
		{
			const float32x4_t v0n = vld1q_f32(V0 + k + 4);
			const float32x4_t v1n = vld1q_f32(V1 + k + 4);
			const float32x4_t v2c = vld1q_f32(V2 + k);
			const float32x4_t v0_zp = vextq_f32(v0c, v0n, 1);
			const float32x4_t v1_zp = vextq_f32(v1c, v1n, 1);
			const float32x4_t v2_yp = vld1q_f32(V2_d1 + k);
			const float32x4_t v0_yp = vld1q_f32(V0_d1 + k);
			const float32x4_t v2_xp = vld1q_f32(V2_d0 + k);
			const float32x4_t v1_xp = vld1q_f32(V1_d0 + k);

			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(v2c, v2_yp), v1c), v1_zp);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(v0c, v0_zp), v2c), v2_xp);
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(v1c, v1_xp), v0c), v0_yp);
			v0c = v0n;
			v1c = v1n;

			const float32x4_t ag0 = UniformGf ? va0 : vmulq_f32(va0, vld1q_f32(gf0 + k));
			const float32x4_t ag1 = UniformGf ? va1 : vmulq_f32(va1, vld1q_f32(gf1 + k));
			const float32x4_t ag2 = UniformGf ? va2 : vmulq_f32(va2, vld1q_f32(gf2 + k));

			float32x4_t r0 = vld1q_f32(I0 + k);
			float32x4_t r1 = vld1q_f32(I1 + k);
			float32x4_t r2 = vld1q_f32(I2 + k);
			if (Lossy)
			{
				r0 = vmulq_f32(vvv0, r0);
				r1 = vmulq_f32(vvv1, r1);
				r2 = vmulq_f32(vvv2, r2);
			}
			vst1q_f32(I0 + k, vaddq_f32(r0, vmulq_f32(ag0, c0)));
			vst1q_f32(I1 + k, vaddq_f32(r1, vmulq_f32(ag1, c1)));
			vst1q_f32(I2 + k, vaddq_f32(r2, vmulq_f32(ag2, c2)));
		}
	}
#elif defined(OPENEMS_CPU_HAS_AVX2_INTRIN)
	if (k + 8 <= fk1)
	{
		const __m256 va0 = _mm256_set1_ps(a0), va1 = _mm256_set1_ps(a1), va2 = _mm256_set1_ps(a2);
		const __m256 vvv0 = _mm256_set1_ps(vv0), vvv1 = _mm256_set1_ps(vv1), vvv2 = _mm256_set1_ps(vv2);
		for (; k + 8 <= fk1; k += 8)
		{
			const __m256 v0c = _mm256_loadu_ps(V0 + k);
			const __m256 v1c = _mm256_loadu_ps(V1 + k);
			const __m256 v2c = _mm256_loadu_ps(V2 + k);
			const __m256 v0_zp = _mm256_loadu_ps(V0 + k + 1);
			const __m256 v1_zp = _mm256_loadu_ps(V1 + k + 1);
			const __m256 v2_yp = _mm256_loadu_ps(V2_d1 + k);
			const __m256 v0_yp = _mm256_loadu_ps(V0_d1 + k);
			const __m256 v2_xp = _mm256_loadu_ps(V2_d0 + k);
			const __m256 v1_xp = _mm256_loadu_ps(V1_d0 + k);

			const __m256 c0 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(v2c, v2_yp), v1c), v1_zp);
			const __m256 c1 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(v0c, v0_zp), v2c), v2_xp);
			const __m256 c2 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(v1c, v1_xp), v0c), v0_yp);

			const __m256 ag0 = UniformGf ? va0 : _mm256_mul_ps(va0, _mm256_loadu_ps(gf0 + k));
			const __m256 ag1 = UniformGf ? va1 : _mm256_mul_ps(va1, _mm256_loadu_ps(gf1 + k));
			const __m256 ag2 = UniformGf ? va2 : _mm256_mul_ps(va2, _mm256_loadu_ps(gf2 + k));

			__m256 r0 = _mm256_loadu_ps(I0 + k);
			__m256 r1 = _mm256_loadu_ps(I1 + k);
			__m256 r2 = _mm256_loadu_ps(I2 + k);
			if (Lossy)
			{
				r0 = _mm256_mul_ps(vvv0, r0);
				r1 = _mm256_mul_ps(vvv1, r1);
				r2 = _mm256_mul_ps(vvv2, r2);
			}
			_mm256_storeu_ps(I0 + k, _mm256_fmadd_ps(ag0, c0, r0));
			_mm256_storeu_ps(I1 + k, _mm256_fmadd_ps(ag1, c1, r1));
			_mm256_storeu_ps(I2 + k, _mm256_fmadd_ps(ag2, c2, r2));
		}
	}
#endif
	for (; k < fk1; ++k)
	{
		const float v0c = V0[k], v1c = V1[k], v2c = V2[k];
		const float c0 = ((v2c - V2_d1[k]) - v1c) + V1[k + 1];
		const float c1 = ((v0c - V0[k + 1]) - v2c) + V2_d0[k];
		const float c2 = ((v1c - V1_d0[k]) - v0c) + V0_d1[k];
		const float ag0 = UniformGf ? a0 : (a0 * gf0[k]);
		const float ag1 = UniformGf ? a1 : (a1 * gf1[k]);
		const float ag2 = UniformGf ? a2 : (a2 * gf2[k]);
		if (Lossy)
		{
			I0[k] = vv0 * I0[k] + ag0 * c0;
			I1[k] = vv1 * I1[k] + ag1 * c1;
			I2[k] = vv2 * I2[k] + ag2 * c2;
		}
		else
		{
			I0[k] += ag0 * c0;
			I1[k] += ag1 * c1;
			I2[k] += ag2 * c2;
		}
	}
}

static inline void UpdateVoltagesLineRange(const Engine_CPU_Kernel& k, const unsigned int pos[3], size_t base, size_t line,
                                           unsigned int r0, unsigned int r1)
{
	if (r0 >= r1)
		return;
	const int F = k.F, S = k.S, M = k.M;
	for (int n=0; n<3; ++n)
	{
		const int nP = (n+1)%3, nPP = (n+2)%3;
		const ptrdiff_t dA = -(ptrdiff_t)((nP==F) ? 1 : (pos[nP]>0 ? k.s[nP] : 0));
		const ptrdiff_t dB = -(ptrdiff_t)((nPP==F) ? 1 : (pos[nPP]>0 ? k.s[nPP] : 0));
		float* V = k.field[0] + n*k.sN + base;
		const float* Ia = k.field[1] + nPP*k.sN + base;
		const float* Ib = k.field[1] + nP*k.sN + base;
		const Engine_CPU_Kernel::Component& c = k.comp[0][n];
		const double slow = c.gS[pos[S]] * c.gM[pos[M]];
		for (uint64_t i=c.first[line]; i<c.first[line+1]; ++i)
		{
			const CellModel_Run& run = c.runs[i];
			unsigned int k0 = Max(run.start, r0);
			const unsigned int k1 = Min(run.stop, r1);
			if (k0>=k1)
				continue;
			const CellModel_Set& set = c.sets[run.set];
			const float a = (float)(set.m*slow);
			if ((k0==0) && (set.cls!=CellModel_Set::ZERO) && ((nP==F) || (nPP==F)))
			{
				UpdateRun(run, set, a, 0, 1, V, Ia, Ib, (nP==F) ? 0 : dA, (nPP==F) ? 0 : dB, c);
				k0 = 1;
			}
			UpdateRun(run, set, a, k0, k1, V, Ia, Ib, dA, dB, c);
		}
	}
}

static inline void UpdateCurrentsLineRange(const Engine_CPU_Kernel& k, const unsigned int pos[3], size_t base, size_t line,
                                           unsigned int r0, unsigned int r1)
{
	if (r0 >= r1)
		return;
	const int F = k.F, S = k.S, M = k.M;
	for (int n=0; n<3; ++n)
	{
		const int nP = (n+1)%3, nPP = (n+2)%3;
		const ptrdiff_t dA = (nP==F) ? 1 : k.s[nP];
		const ptrdiff_t dB = (nPP==F) ? 1 : k.s[nPP];
		float* I = k.field[1] + n*k.sN + base;
		const float* Va = k.field[0] + nPP*k.sN + base;
		const float* Vb = k.field[0] + nP*k.sN + base;
		const Engine_CPU_Kernel::Component& c = k.comp[1][n];
		const double slow = c.gS[pos[S]] * c.gM[pos[M]];
		for (uint64_t i=c.first[line]; i<c.first[line+1]; ++i)
		{
			const CellModel_Run& run = c.runs[i];
			const unsigned int k0 = Max(run.start, r0);
			const unsigned int k1 = Min(run.stop, r1);
			if (k0<k1)
			{
				const CellModel_Set& set = c.sets[run.set];
				UpdateRun(run, set, (float)(set.m*slow), k0, k1, I, Va, Vb, dA, dB, c);
			}
		}
	}
}

void UpdateVoltages(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3])
{
	const int F = k.F, S = k.S, M = k.M;
	const bool canFastZ = (F == 2) && (k.fastLines[0] != nullptr);
	const bool uniAll = k.gfUniformAll[0];
	const float* gf0 = k.comp[0][0].gf;
	const float* gf1 = k.comp[0][1].gf;
	const float* gf2 = k.comp[0][2].gf;
	unsigned int pos[3];
	pos[F] = 0;
	for (pos[S]=start[S]; pos[S]<stop[S]; ++pos[S])
		for (pos[M]=start[M]; pos[M]<stop[M]; ++pos[M])
		{
			const size_t base = pos[S]*k.s[S] + pos[M]*k.s[M];
			const size_t line = (size_t)pos[S]*k.numLines[M] + pos[M];
			if (canFastZ)
			{
				const Engine_CPU_Kernel::FastLine& fl = k.fastLines[0][line];
				if (fl.cls != 0)
				{
					const unsigned int fk0 = Max(fl.k0, start[2]);
					const unsigned int fk1 = Min(fl.k1, stop[2]);
					if (fk0 + 8 <= fk1)
					{
						UpdateVoltagesLineRange(k, pos, base, line, start[2], fk0);
						const ptrdiff_t d0 = -(ptrdiff_t)(pos[0] > 0 ? k.s[0] : 0);
						const ptrdiff_t d1 = -(ptrdiff_t)(pos[1] > 0 ? k.s[1] : 0);
						float* V0 = k.field[0] + base;
						float* V1 = V0 + k.sN;
						float* V2 = V1 + k.sN;
						const float* I0 = k.field[1] + base;
						const float* I1 = I0 + k.sN;
						const float* I2 = I1 + k.sN;
						if (fl.cls == 1)
						{
							if (uniAll) UpdateVoltagesFusedZ<false, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, fl, gf0, gf1, gf2);
							else        UpdateVoltagesFusedZ<false, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, fl, gf0, gf1, gf2);
						}
						else
						{
							if (uniAll) UpdateVoltagesFusedZ<true, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, fl, gf0, gf1, gf2);
							else        UpdateVoltagesFusedZ<true, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, fl, gf0, gf1, gf2);
						}
						UpdateVoltagesLineRange(k, pos, base, line, fk1, stop[2]);
						continue;
					}
				}
			}
			UpdateVoltagesLineRange(k, pos, base, line, start[F], stop[F]);
		}
}

void UpdateCurrents(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3])
{
	const int F = k.F, S = k.S, M = k.M;
	const bool canFastZ = (F == 2) && (k.fastLines[1] != nullptr);
	const bool uniAll = k.gfUniformAll[1];
	const float* gf0 = k.comp[1][0].gf;
	const float* gf1 = k.comp[1][1].gf;
	const float* gf2 = k.comp[1][2].gf;
	const ptrdiff_t d0 = (ptrdiff_t)k.s[0];
	const ptrdiff_t d1 = (ptrdiff_t)k.s[1];
	unsigned int pos[3];
	pos[F] = 0;
	for (pos[S]=start[S]; pos[S]<stop[S]; ++pos[S])
		for (pos[M]=start[M]; pos[M]<stop[M]; ++pos[M])
		{
			const size_t base = pos[S]*k.s[S] + pos[M]*k.s[M];
			const size_t line = (size_t)pos[S]*k.numLines[M] + pos[M];
			if (canFastZ)
			{
				const Engine_CPU_Kernel::FastLine& fl = k.fastLines[1][line];
				if (fl.cls != 0)
				{
					const unsigned int fk0 = Max(fl.k0, start[2]);
					const unsigned int fk1 = Min(fl.k1, stop[2]);
					if (fk0 + 8 <= fk1)
					{
						UpdateCurrentsLineRange(k, pos, base, line, start[2], fk0);
						float* I0 = k.field[1] + base;
						float* I1 = I0 + k.sN;
						float* I2 = I1 + k.sN;
						const float* V0 = k.field[0] + base;
						const float* V1 = V0 + k.sN;
						const float* V2 = V1 + k.sN;
						if (fl.cls == 1)
						{
							if (uniAll) UpdateCurrentsFusedZ<false, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, fl, gf0, gf1, gf2);
							else        UpdateCurrentsFusedZ<false, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, fl, gf0, gf1, gf2);
						}
						else
						{
							if (uniAll) UpdateCurrentsFusedZ<true, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, fl, gf0, gf1, gf2);
							else        UpdateCurrentsFusedZ<true, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, fl, gf0, gf1, gf2);
						}
						UpdateCurrentsLineRange(k, pos, base, line, fk1, stop[2]);
						continue;
					}
				}
			}
			UpdateCurrentsLineRange(k, pos, base, line, start[F], stop[F]);
		}
}

}
