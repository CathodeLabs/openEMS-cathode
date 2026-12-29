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
// functions and the entry points: nothing here may be shared with the
// other instruction sets through the linker (see engine_cpu_kernel.h).
//
// Per line of the fast axis in the box, fused 3-component segments handle
// LOSSLESS, LOSSY, UPML and UPML_PROFILE
// for any fast axis F in {0, 1, 2} via cyclic components c0=(F+1)%3,
// c1=(F+2)%3, c2=F. Pipelined V(s,m) + I(s-1,m) fuses all 6 components in
// registers for LOSSLESS/LOSSY and single-flux UPML slabs.

#include <type_traits>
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

//! Whether the vector loop takes the first line of the fast axis too: the neighbour below it is the line itself
static inline bool FirstInVector(unsigned int stop)
{
#if defined(OPENEMS_CPU_HAS_NEON)
	return stop>=4;
#else
	(void)stop;
	return false;
#endif
}

#ifndef ENGINE_CPU_NOINLINE
#if defined(__GNUC__)
#define ENGINE_CPU_NOINLINE __attribute__((noinline))
#define ENGINE_CPU_LAMBDA_INLINE __attribute__((always_inline))
#elif defined(_MSC_VER)
#define ENGINE_CPU_NOINLINE __declspec(noinline)
#define ENGINE_CPU_LAMBDA_INLINE
#else
#define ENGINE_CPU_NOINLINE
#define ENGINE_CPU_LAMBDA_INLINE
#endif
#endif

//! the DISP class, apart so that UpdateRun() stays small enough to be inlined into the loops of the other classes
static ENGINE_CPU_NOINLINE void UpdateRunDisp(const CellModel_Run& run, const CellModel_Set& set, float a, unsigned int k0, unsigned int k1,
                                              float* __restrict X, const float* __restrict A, const float* __restrict B,
                                              ptrdiff_t dA, ptrdiff_t dB, const Engine_CPU_Kernel::Component& c)
{
	const float vv = set.vv;
	const float* __restrict gf = c.gf;
	const bool uniGf = c.gfUniform;
	const float agConst = uniGf ? (a * c.gfConst) : a;
	const ptrdiff_t len = (ptrdiff_t)run.stop - (ptrdiff_t)run.start;
	const CellModel_Pole* P = c.poles + set.offset;
	const CellModel_Pole* D = P + set.nl;
	float* const S = c.state + ((ptrdiff_t)run.u - (ptrdiff_t)run.start);
	const unsigned int CHUNK = 64;
	alignas(16) float pre[CHUNK];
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
				unsigned int k = c0;
#if defined(OPENEMS_CPU_HAS_NEON)
				const float32x4_t vkl = vdupq_n_f32(kl), vki = vdupq_n_f32(ki), vke = vdupq_n_f32(ke);
				for (; k + 4 <= c1; k += 4)
				{
					const float32x4_t jv = vld1q_f32(J + k);
					const float32x4_t lv = vaddq_f32(vld1q_f32(L + k), vmulq_f32(vkl, jv));
					vst1q_f32(L + k, lv);
					vst1q_f32(J + k, vaddq_f32(vmulq_f32(jv, vki), vmulq_f32(vke, vsubq_f32(vld1q_f32(X + k), lv))));
				}
#endif
				for (; k<c1; ++k)
				{
					L[k] += kl*J[k];
					J[k] = J[k]*ki + ke*(X[k] - L[k]);
				}
			}
			else
			{
				unsigned int k = c0;
#if defined(OPENEMS_CPU_HAS_NEON)
				const float32x4_t vki = vdupq_n_f32(ki), vke = vdupq_n_f32(ke);
				for (; k + 4 <= c1; k += 4)
				{
					const float32x4_t jv = vld1q_f32(J + k);
					vst1q_f32(J + k, vaddq_f32(vmulq_f32(jv, vki), vmulq_f32(vke, vld1q_f32(X + k))));
				}
#endif
				for (; k<c1; ++k)
					J[k] = J[k]*ki + ke*X[k];
			}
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
				unsigned int k = c0;
#if defined(OPENEMS_CPU_HAS_NEON)
				const float32x4_t vkr = vdupq_n_f32(kr), vkd = vdupq_n_f32(kd);
				for (; k + 4 <= c1; k += 4)
				{
					const float32x4_t wo = vld1q_f32(W + k);
					const float32x4_t w = vaddq_f32(vmulq_f32(vkr, wo), vmulq_f32(vkd, vld1q_f32(X + k)));
					vst1q_f32(pre + (k - c0), vaddq_f32(vld1q_f32(pre + (k - c0)), vsubq_f32(w, wo)));
					vst1q_f32(W + k, w);
				}
#endif
				for (; k<c1; ++k)
				{
					const float w = kr*W[k] + kd*X[k];
					pre[k-c0] += w - W[k];
					W[k] = w;
				}
			}
		}
		{
			const float* __restrict Ad = A + dA;
			const float* __restrict Bd = B + dB;
			unsigned int k = c0;
#if defined(OPENEMS_CPU_HAS_NEON)
			const float32x4_t vvv = vdupq_n_f32(vv);
			if (uniGf)
			{
				const float32x4_t vag = vdupq_n_f32(agConst);
				for (; k + 4 <= c1; k += 4)
				{
					const float32x4_t curl = vaddq_f32(vsubq_f32(vsubq_f32(vld1q_f32(A + k), vld1q_f32(Ad + k)), vld1q_f32(B + k)), vld1q_f32(Bd + k));
					vst1q_f32(X + k, vaddq_f32(vmulq_f32(vvv, vld1q_f32(X + k)), vmulq_f32(vag, curl)));
				}
			}
			else
			{
				const float32x4_t va = vdupq_n_f32(a);
				for (; k + 4 <= c1; k += 4)
				{
					const float32x4_t curl = vaddq_f32(vsubq_f32(vsubq_f32(vld1q_f32(A + k), vld1q_f32(Ad + k)), vld1q_f32(B + k)), vld1q_f32(Bd + k));
					const float32x4_t ag = vmulq_f32(va, vld1q_f32(gf + k));
					vst1q_f32(X + k, vaddq_f32(vmulq_f32(vvv, vld1q_f32(X + k)), vmulq_f32(ag, curl)));
				}
			}
#endif
			if (uniGf)
				for (; k<c1; ++k)
					X[k] = vv*X[k] + agConst*(A[k] - Ad[k] - B[k] + Bd[k]);
			else
				for (; k<c1; ++k)
					X[k] = vv*X[k] + a*gf[k]*(A[k] - Ad[k] - B[k] + Bd[k]);
		}
		if (set.nd>0)
		{
			const float share = set.share;
			unsigned int k = c0;
#if defined(OPENEMS_CPU_HAS_NEON)
			const float32x4_t vshare = vdupq_n_f32(share);
			for (; k + 4 <= c1; k += 4)
			{
				const float32x4_t y = vsubq_f32(vld1q_f32(X + k), vld1q_f32(pre + (k - c0)));
				vst1q_f32(X + k, vsubq_f32(y, vmulq_f32(vshare, y)));
			}
#endif
			for (; k<c1; ++k)
			{
				const float y = X[k] - pre[k-c0];
				X[k] = y - share*y;
			}
			for (unsigned int p=0; p<set.nd; ++p)
			{
				const float kd = D[p].k_ext;
				float* __restrict W = Wd + p*len;
				unsigned int kw = c0;
#if defined(OPENEMS_CPU_HAS_NEON)
				const float32x4_t vkd = vdupq_n_f32(kd);
				for (; kw + 4 <= c1; kw += 4)
					vst1q_f32(W + kw, vaddq_f32(vld1q_f32(W + kw), vmulq_f32(vkd, vld1q_f32(X + kw))));
#endif
				for (; kw<c1; ++kw)
					W[kw] += kd*X[kw];
			}
		}
		s = S;
		for (unsigned int p=0; p<set.nl; ++p)
		{
			const float* __restrict J = s;
			s += (P[p].k_lor!=0) ? 2*len : len;
			unsigned int k = c0;
#if defined(OPENEMS_CPU_HAS_NEON)
			for (; k + 4 <= c1; k += 4)
				vst1q_f32(X + k, vsubq_f32(vld1q_f32(X + k), vld1q_f32(J + k)));
#endif
			for (; k<c1; ++k)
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
		UpdateRunProfile(run, set, a, k0, k1, X, A, B, dA, dB, c);
		break;
	}
}

static ENGINE_CPU_NOINLINE void UpdateVoltagesLineRange(const Engine_CPU_Kernel& k, const unsigned int pos[3], size_t base, size_t line,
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

static ENGINE_CPU_NOINLINE void UpdateCurrentsLineRange(const Engine_CPU_Kernel& k, const unsigned int pos[3], size_t base, size_t line,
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

// ============================================================================
// Leaf SIMD 3-component kernels (NOINLINE to keep register allocation tight
// and avoid instruction-cache bloat in the line dispatchers)
// ============================================================================

template <bool Lossy, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateVoltagesFused(unsigned int fk0, unsigned int fk1,
                                                    float* __restrict V0, float* __restrict V1, float* __restrict V2,
                                                    const float* __restrict I0, const float* __restrict I1, const float* __restrict I2,
                                                    ptrdiff_t d0, ptrdiff_t d1,
                                                    const Engine_CPU_Kernel::FastSeg& seg,
                                                    const float* __restrict gf0, const float* __restrict gf1, const float* __restrict gf2)
{
	const float a0 = seg.a[0], a1 = seg.a[1], a2 = seg.a[2];
	const float vv0 = seg.vv[0], vv1 = seg.vv[1], vv2 = seg.vv[2];
	const float* __restrict I0_d1 = I0 + d1;
	const float* __restrict I2_d1 = I2 + d1;
	const float* __restrict I1_d0 = I1 + d0;
	const float* __restrict I2_d0 = I2 + d0;
	unsigned int k = fk0;
	if (k == 0 && k < fk1 && !FirstInVector(fk1))
	{
		const float i0c = I0[0], i1c = I1[0], i2c = I2[0];
		const float c0 = ((i2c - I2_d1[0]) - i1c) + i1c;   // rounds like the other lines
		const float c1 = -i2c + I2_d0[0];
		const float c2 = ((i1c - I1_d0[0]) - i0c) + I0_d1[0];
		const float ag0 = UniformGf ? a0 : (a0 * gf0[0]);
		const float ag1 = UniformGf ? a1 : (a1 * gf1[0]);
		const float ag2 = UniformGf ? a2 : (a2 * gf2[0]);
		if constexpr (Lossy) { V0[0] = vv0 * V0[0] + ag0 * c0; V1[0] = vv1 * V1[0] + ag1 * c1; V2[0] = vv2 * V2[0] + ag2 * c2; }
		else                 { V0[0] += ag0 * c0;              V1[0] += ag1 * c1;              V2[0] += ag2 * c2; }
		k = 1;
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		const float32x4_t va0 = vdupq_n_f32(a0), va1 = vdupq_n_f32(a1), va2 = vdupq_n_f32(a2);
		const float32x4_t vvv0 = vdupq_n_f32(vv0), vvv1 = vdupq_n_f32(vv1), vvv2 = vdupq_n_f32(vv2);
		float32x4_t i0_prev = vdupq_n_f32(I0[k > 0 ? k - 1 : 0]);
		float32x4_t i1_prev = vdupq_n_f32(I1[k > 0 ? k - 1 : 0]);
		for (; k + 4 <= fk1; k += 4)
		{
			const float32x4_t i0c = vld1q_f32(I0 + k);
			const float32x4_t i1c = vld1q_f32(I1 + k);
			const float32x4_t i2c = vld1q_f32(I2 + k);
			const float32x4_t i0_zm = vextq_f32(i0_prev, i0c, 3);
			const float32x4_t i1_zm = vextq_f32(i1_prev, i1c, 3);
			i0_prev = i0c;
			i1_prev = i1c;
			const float32x4_t i2_d1 = vld1q_f32(I2_d1 + k);
			const float32x4_t i0_d1 = vld1q_f32(I0_d1 + k);
			const float32x4_t i2_d0 = vld1q_f32(I2_d0 + k);
			const float32x4_t i1_d0 = vld1q_f32(I1_d0 + k);

			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, i2_d1), i1c), i1_zm);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), i2_d0);
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, i1_d0), i0c), i0_d1);

			const float32x4_t ag0 = UniformGf ? va0 : vmulq_f32(va0, vld1q_f32(gf0 + k));
			const float32x4_t ag1 = UniformGf ? va1 : vmulq_f32(va1, vld1q_f32(gf1 + k));
			const float32x4_t ag2 = UniformGf ? va2 : vmulq_f32(va2, vld1q_f32(gf2 + k));

			float32x4_t r0 = vld1q_f32(V0 + k);
			float32x4_t r1 = vld1q_f32(V1 + k);
			float32x4_t r2 = vld1q_f32(V2 + k);
			if constexpr (Lossy)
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
			const __m256 i2_d1 = _mm256_loadu_ps(I2_d1 + k);
			const __m256 i0_d1 = _mm256_loadu_ps(I0_d1 + k);
			const __m256 i2_d0 = _mm256_loadu_ps(I2_d0 + k);
			const __m256 i1_d0 = _mm256_loadu_ps(I1_d0 + k);

			const __m256 c0 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(i2c, i2_d1), i1c), i1_zm);
			const __m256 c1 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(i0c, i0_zm), i2c), i2_d0);
			const __m256 c2 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(i1c, i1_d0), i0c), i0_d1);

			const __m256 ag0 = UniformGf ? va0 : _mm256_mul_ps(va0, _mm256_loadu_ps(gf0 + k));
			const __m256 ag1 = UniformGf ? va1 : _mm256_mul_ps(va1, _mm256_loadu_ps(gf1 + k));
			const __m256 ag2 = UniformGf ? va2 : _mm256_mul_ps(va2, _mm256_loadu_ps(gf2 + k));

			__m256 r0 = _mm256_loadu_ps(V0 + k);
			__m256 r1 = _mm256_loadu_ps(V1 + k);
			__m256 r2 = _mm256_loadu_ps(V2 + k);
			if constexpr (Lossy)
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
		if constexpr (Lossy)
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

template <bool Lossy, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateCurrentsFused(unsigned int fk0, unsigned int fk1,
                                                    float* __restrict I0, float* __restrict I1, float* __restrict I2,
                                                    const float* __restrict V0, const float* __restrict V1, const float* __restrict V2,
                                                    ptrdiff_t d0, ptrdiff_t d1,
                                                    const Engine_CPU_Kernel::FastSeg& seg,
                                                    const float* __restrict gf0, const float* __restrict gf1, const float* __restrict gf2)
{
	const float a0 = seg.a[0], a1 = seg.a[1], a2 = seg.a[2];
	const float vv0 = seg.vv[0], vv1 = seg.vv[1], vv2 = seg.vv[2];
	const float* __restrict V0_d1 = V0 + d1;
	const float* __restrict V2_d1 = V2 + d1;
	const float* __restrict V1_d0 = V1 + d0;
	const float* __restrict V2_d0 = V2 + d0;
	unsigned int k = fk0;
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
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
			const float32x4_t v2_d1 = vld1q_f32(V2_d1 + k);
			const float32x4_t v0_d1 = vld1q_f32(V0_d1 + k);
			const float32x4_t v2_d0 = vld1q_f32(V2_d0 + k);
			const float32x4_t v1_d0 = vld1q_f32(V1_d0 + k);

			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(v2c, v2_d1), v1c), v1_zp);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(v0c, v0_zp), v2c), v2_d0);
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(v1c, v1_d0), v0c), v0_d1);
			v0c = v0n;
			v1c = v1n;

			const float32x4_t ag0 = UniformGf ? va0 : vmulq_f32(va0, vld1q_f32(gf0 + k));
			const float32x4_t ag1 = UniformGf ? va1 : vmulq_f32(va1, vld1q_f32(gf1 + k));
			const float32x4_t ag2 = UniformGf ? va2 : vmulq_f32(va2, vld1q_f32(gf2 + k));

			float32x4_t r0 = vld1q_f32(I0 + k);
			float32x4_t r1 = vld1q_f32(I1 + k);
			float32x4_t r2 = vld1q_f32(I2 + k);
			if constexpr (Lossy)
			{
				r0 = vmulq_f32(vvv0, r0);
				r1 = vmulq_f32(vvv1, r1);
				r2 = vmulq_f32(vvv2, r2);
			}
			vst1q_f32(I0 + k, vaddq_f32(r0, vmulq_f32(ag0, c0)));
			vst1q_f32(I1 + k, vaddq_f32(r1, vmulq_f32(ag1, c1)));
			vst1q_f32(I2 + k, vaddq_f32(r2, vmulq_f32(ag2, c2)));
		}
		if (k + 4 <= fk1)
		{
			const float32x4_t v2c = vld1q_f32(V2 + k);
			const float32x4_t v0_zp = vld1q_f32(V0 + k + 1);
			const float32x4_t v1_zp = vld1q_f32(V1 + k + 1);
			const float32x4_t v2_d1 = vld1q_f32(V2_d1 + k);
			const float32x4_t v0_d1 = vld1q_f32(V0_d1 + k);
			const float32x4_t v2_d0 = vld1q_f32(V2_d0 + k);
			const float32x4_t v1_d0 = vld1q_f32(V1_d0 + k);

			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(v2c, v2_d1), v1c), v1_zp);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(v0c, v0_zp), v2c), v2_d0);
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(v1c, v1_d0), v0c), v0_d1);

			const float32x4_t ag0 = UniformGf ? va0 : vmulq_f32(va0, vld1q_f32(gf0 + k));
			const float32x4_t ag1 = UniformGf ? va1 : vmulq_f32(va1, vld1q_f32(gf1 + k));
			const float32x4_t ag2 = UniformGf ? va2 : vmulq_f32(va2, vld1q_f32(gf2 + k));

			float32x4_t r0 = vld1q_f32(I0 + k);
			float32x4_t r1 = vld1q_f32(I1 + k);
			float32x4_t r2 = vld1q_f32(I2 + k);
			if constexpr (Lossy)
			{
				r0 = vmulq_f32(vvv0, r0);
				r1 = vmulq_f32(vvv1, r1);
				r2 = vmulq_f32(vvv2, r2);
			}
			vst1q_f32(I0 + k, vaddq_f32(r0, vmulq_f32(ag0, c0)));
			vst1q_f32(I1 + k, vaddq_f32(r1, vmulq_f32(ag1, c1)));
			vst1q_f32(I2 + k, vaddq_f32(r2, vmulq_f32(ag2, c2)));
			k += 4;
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
			const __m256 v2_d1 = _mm256_loadu_ps(V2_d1 + k);
			const __m256 v0_d1 = _mm256_loadu_ps(V0_d1 + k);
			const __m256 v2_d0 = _mm256_loadu_ps(V2_d0 + k);
			const __m256 v1_d0 = _mm256_loadu_ps(V1_d0 + k);

			const __m256 c0 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(v2c, v2_d1), v1c), v1_zp);
			const __m256 c1 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(v0c, v0_zp), v2c), v2_d0);
			const __m256 c2 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(v1c, v1_d0), v0c), v0_d1);

			const __m256 ag0 = UniformGf ? va0 : _mm256_mul_ps(va0, _mm256_loadu_ps(gf0 + k));
			const __m256 ag1 = UniformGf ? va1 : _mm256_mul_ps(va1, _mm256_loadu_ps(gf1 + k));
			const __m256 ag2 = UniformGf ? va2 : _mm256_mul_ps(va2, _mm256_loadu_ps(gf2 + k));

			__m256 r0 = _mm256_loadu_ps(I0 + k);
			__m256 r1 = _mm256_loadu_ps(I1 + k);
			__m256 r2 = _mm256_loadu_ps(I2 + k);
			if constexpr (Lossy)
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
		if constexpr (Lossy)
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

//! The common three-flux slab needs no per-component mask checks in the vector loop.
#if defined(OPENEMS_CPU_HAS_NEON)
// The first N cells of a vector, for the last 1 to 3 cells of a segment: nothing past them is written
template <int N> static inline float32x4_t LoadN(const float* p)
{
	if constexpr (N==4)
		return vld1q_f32(p);
	else if constexpr (N==1)
		return vld1q_lane_f32(p, vdupq_n_f32(0), 0);
	else if constexpr (N==3)
		return vld1q_lane_f32(p+2, vcombine_f32(vld1_f32(p), vdup_n_f32(0)), 2);
	else
		return vcombine_f32(vld1_f32(p), vdup_n_f32(0));
}
template <int N> static inline void StoreN(float* p, float32x4_t v)
{
	if constexpr (N==4)
		vst1q_f32(p, v);
	else if constexpr (N==1)
		vst1q_lane_f32(p, v, 0);
	else
	{
		vst1_f32(p, vget_low_f32(v));
		if constexpr (N==3)
			vst1q_lane_f32(p+2, v, 2);
	}
}

// The factors that are not exactly 1 in component J of a three-flux UPML cell. Slab = 1+L (FastSeg::slab): a PML
// graded along one axis only, where component L has uvv==1 and ufo==ufn, L+1 vv==uvv==1, L+2 vv==1 and ufo==ufn.
// A product with 1 is exact, so leaving it out changes no result. Slab = 0: any coefficients
template <int Slab, int J> struct SlabFlux
{
	static constexpr bool L = (Slab>0) && (J==Slab-1), C1 = (Slab>0) && (J==Slab%3), C2 = (Slab>0) && (J==(Slab+1)%3);
	static constexpr bool MulVV = !(C1 || C2), MulUVV = !(L || C1), OneUF = L || C2;
};
#endif

template <bool IsCurr, bool UniformGf, bool ThreeFlux = false>
static ENGINE_CPU_NOINLINE void UpdateUpmlFused(unsigned int fk0, unsigned int fk1,
                                                float* __restrict X0, float* __restrict X1, float* __restrict X2,
                                                const float* __restrict Y0, const float* __restrict Y1, const float* __restrict Y2,
                                                ptrdiff_t d0, ptrdiff_t d1,
                                                const Engine_CPU_Kernel::FastSeg& seg, const Engine_CPU_Kernel::FastUpml& up,
                                                float* __restrict F0, float* __restrict F1, float* __restrict F2,
                                                const float* __restrict gf0, const float* __restrict gf1, const float* __restrict gf2)
{
	const float a0 = seg.a[0], a1 = seg.a[1], a2 = seg.a[2];
	const float vv0 = seg.vv[0], vv1 = seg.vv[1], vv2 = seg.vv[2];
	const float uvv0 = up.uvv[0], uvv1 = up.uvv[1], uvv2 = up.uvv[2];
	const float ufo0 = up.ufo[0], ufo1 = up.ufo[1], ufo2 = up.ufo[2];
	const float ufn0 = up.ufn[0], ufn1 = up.ufn[1], ufn2 = up.ufn[2];
	const uint8_t mask = ThreeFlux ? 7u : seg.mask;
	const float* __restrict Y0_d1 = Y0 + d1;
	const float* __restrict Y2_d1 = Y2 + d1;
	const float* __restrict Y1_d0 = Y1 + d0;
	const float* __restrict Y2_d0 = Y2 + d0;
	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float y0s, float y1s) ENGINE_CPU_LAMBDA_INLINE {
		const float y0c = Y0[kk], y1c = Y1[kk], y2c = Y2[kk];
		const float c0 = ((y2c - Y2_d1[kk]) - y1c) + y1s;
		const float c1 = ((y0c - y0s) - y2c) + Y2_d0[kk];
		const float c2 = ((y1c - Y1_d0[kk]) - y0c) + Y0_d1[kk];
		const float ag0 = UniformGf ? a0 : (a0 * gf0[kk]);
		const float ag1 = UniformGf ? a1 : (a1 * gf1[kk]);
		const float ag2 = UniformGf ? a2 : (a2 * gf2[kk]);
		if (mask & 1) { const float fn = vv0 * F0[kk] + ag0 * c0; X0[kk] = uvv0 * X0[kk] - ufo0 * F0[kk] + ufn0 * fn; F0[kk] = fn; }
		else          { X0[kk] = vv0 * X0[kk] + ag0 * c0; }
		if (mask & 2) { const float fn = vv1 * F1[kk] + ag1 * c1; X1[kk] = uvv1 * X1[kk] - ufo1 * F1[kk] + ufn1 * fn; F1[kk] = fn; }
		else          { X1[kk] = vv1 * X1[kk] + ag1 * c1; }
		if (mask & 4) { const float fn = vv2 * F2[kk] + ag2 * c2; X2[kk] = uvv2 * X2[kk] - ufo2 * F2[kk] + ufn2 * fn; F2[kk] = fn; }
		else          { X2[kk] = vv2 * X2[kk] + ag2 * c2; }
	};
	if constexpr (!IsCurr)
	{
		if (k == 0 && k < fk1 && !FirstInVector(fk1))
		{
			scalarOne(0, Y0[0], Y1[0]);
			k = 1;
		}
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		const float32x4_t v_a   = {a0, a1, a2, 0.0f};
		const float32x4_t v_vv  = {vv0, vv1, vv2, 0.0f};
		const float32x4_t v_uvv = {uvv0, uvv1, uvv2, 0.0f};
		const float32x4_t v_ufo = {ufo0, ufo1, ufo2, 0.0f};
		const float32x4_t v_ufn = {ufn0, ufn1, ufn2, 0.0f};
		auto body = [&](unsigned int kk, float32x4_t y0c, float32x4_t y1c, float32x4_t y0_s, float32x4_t y1_s) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t y2c = vld1q_f32(Y2 + kk);
			const float32x4_t y2_d1 = vld1q_f32(Y2_d1 + kk);
			const float32x4_t y0_d1 = vld1q_f32(Y0_d1 + kk);
			const float32x4_t y2_d0 = vld1q_f32(Y2_d0 + kk);
			const float32x4_t y1_d0 = vld1q_f32(Y1_d0 + kk);

			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(y2c, y2_d1), y1c), y1_s);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(y0c, y0_s), y2c), y2_d0);
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(y1c, y1_d0), y0c), y0_d1);

			const float32x4_t agc0 = UniformGf ? vmulq_laneq_f32(c0, v_a, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gf0 + kk), v_a, 0), c0);
			const float32x4_t agc1 = UniformGf ? vmulq_laneq_f32(c1, v_a, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gf1 + kk), v_a, 1), c1);
			const float32x4_t agc2 = UniformGf ? vmulq_laneq_f32(c2, v_a, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gf2 + kk), v_a, 2), c2);

			const float32x4_t x0 = vld1q_f32(X0 + kk);
			const float32x4_t x1 = vld1q_f32(X1 + kk);
			const float32x4_t x2 = vld1q_f32(X2 + kk);

			if (mask & 1)
			{
				const float32x4_t f0 = vld1q_f32(F0 + kk);
				const float32x4_t fn0 = vaddq_f32(vmulq_laneq_f32(f0, v_vv, 0), agc0);
				vst1q_f32(X0 + kk, vaddq_f32(vsubq_f32(vmulq_laneq_f32(x0, v_uvv, 0), vmulq_laneq_f32(f0, v_ufo, 0)), vmulq_laneq_f32(fn0, v_ufn, 0)));
				vst1q_f32(F0 + kk, fn0);
			}
			else
				vst1q_f32(X0 + kk, vaddq_f32(vmulq_laneq_f32(x0, v_vv, 0), agc0));

			if (mask & 2)
			{
				const float32x4_t f1 = vld1q_f32(F1 + kk);
				const float32x4_t fn1 = vaddq_f32(vmulq_laneq_f32(f1, v_vv, 1), agc1);
				vst1q_f32(X1 + kk, vaddq_f32(vsubq_f32(vmulq_laneq_f32(x1, v_uvv, 1), vmulq_laneq_f32(f1, v_ufo, 1)), vmulq_laneq_f32(fn1, v_ufn, 1)));
				vst1q_f32(F1 + kk, fn1);
			}
			else
				vst1q_f32(X1 + kk, vaddq_f32(vmulq_laneq_f32(x1, v_vv, 1), agc1));

			if (mask & 4)
			{
				const float32x4_t f2 = vld1q_f32(F2 + kk);
				const float32x4_t fn2 = vaddq_f32(vmulq_laneq_f32(f2, v_vv, 2), agc2);
				vst1q_f32(X2 + kk, vaddq_f32(vsubq_f32(vmulq_laneq_f32(x2, v_uvv, 2), vmulq_laneq_f32(f2, v_ufo, 2)), vmulq_laneq_f32(fn2, v_ufn, 2)));
				vst1q_f32(F2 + kk, fn2);
			}
			else
				vst1q_f32(X2 + kk, vaddq_f32(vmulq_laneq_f32(x2, v_vv, 2), agc2));
		};
		if constexpr (!IsCurr)
		{
			float32x4_t y0_prev = vdupq_n_f32(Y0[k > 0 ? k - 1 : 0]);
			float32x4_t y1_prev = vdupq_n_f32(Y1[k > 0 ? k - 1 : 0]);
			for (; k + 4 <= fk1; k += 4)
			{
				const float32x4_t y0c = vld1q_f32(Y0 + k);
				const float32x4_t y1c = vld1q_f32(Y1 + k);
				const float32x4_t y0_s = vextq_f32(y0_prev, y0c, 3);
				const float32x4_t y1_s = vextq_f32(y1_prev, y1c, 3);
				y0_prev = y0c;
				y1_prev = y1c;
				body(k, y0c, y1c, y0_s, y1_s);
			}
		}
		else
		{
			float32x4_t y0c = vld1q_f32(Y0 + k);
			float32x4_t y1c = vld1q_f32(Y1 + k);
			for (; k + 8 <= fk1; k += 4)
			{
				const float32x4_t y0n = vld1q_f32(Y0 + k + 4);
				const float32x4_t y1n = vld1q_f32(Y1 + k + 4);
				body(k, y0c, y1c, vextq_f32(y0c, y0n, 1), vextq_f32(y1c, y1n, 1));
				y0c = y0n;
				y1c = y1n;
			}
			if (k + 4 <= fk1)
			{
				body(k, y0c, y1c, vld1q_f32(Y0 + k + 1), vld1q_f32(Y1 + k + 1));
				k += 4;
			}
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, IsCurr ? Y0[k + 1] : Y0[k - 1], IsCurr ? Y1[k + 1] : Y1[k - 1]);
}

//! Fused 3-component UPML_PROFILE update (including constant LOSSLESS/LOSSY components)
template <bool IsCurr, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateProfFused(unsigned int fk0, unsigned int fk1,
                                                float* __restrict X0, float* __restrict X1, float* __restrict X2,
                                                const float* __restrict Y0, const float* __restrict Y1, const float* __restrict Y2,
                                                ptrdiff_t d0, ptrdiff_t d1,
                                                const Engine_CPU_Kernel::FastSeg& seg,
                                                const Engine_CPU_Kernel::FastProf& fp,
                                                const Engine_CPU_Kernel::Component& cc0,
                                                const Engine_CPU_Kernel::Component& cc1,
                                                const Engine_CPU_Kernel::Component& cc2)
{
	const float slow0 = fp.slow[0], slow1 = fp.slow[1], slow2 = fp.slow[2];
	const float a0 = seg.a[0], a1 = seg.a[1], a2 = seg.a[2];
	const float cvv0 = seg.vv[0], cvv1 = seg.vv[1], cvv2 = seg.vv[2];
	const ptrdiff_t p0 = (ptrdiff_t)fp.profOff[0], p1 = (ptrdiff_t)fp.profOff[1], p2 = (ptrdiff_t)fp.profOff[2];
	const float* __restrict m0 = cc0.profile[0] + p0; const float* __restrict vv0 = cc0.profile[1] + p0;
	const float* __restrict uvv0 = cc0.profile[2] + p0; const float* __restrict ufo0 = cc0.profile[3] + p0; const float* __restrict ufn0 = cc0.profile[4] + p0;
	const float* __restrict m1 = cc1.profile[0] + p1; const float* __restrict vv1 = cc1.profile[1] + p1;
	const float* __restrict uvv1 = cc1.profile[2] + p1; const float* __restrict ufo1 = cc1.profile[3] + p1; const float* __restrict ufn1 = cc1.profile[4] + p1;
	const float* __restrict m2 = cc2.profile[0] + p2; const float* __restrict vv2 = cc2.profile[1] + p2;
	const float* __restrict uvv2 = cc2.profile[2] + p2; const float* __restrict ufo2 = cc2.profile[3] + p2; const float* __restrict ufn2 = cc2.profile[4] + p2;
	const float* __restrict gf0 = cc0.gf; const float* __restrict gf1 = cc1.gf; const float* __restrict gf2 = cc2.gf;
	const float gfc0 = cc0.gfConst, gfc1 = cc1.gfConst, gfc2 = cc2.gfConst;
	float* __restrict F0 = cc0.state + (ptrdiff_t)fp.stateOff[0];
	float* __restrict F1 = cc1.state + (ptrdiff_t)fp.stateOff[1];
	float* __restrict F2 = cc2.state + (ptrdiff_t)fp.stateOff[2];
	const bool s0 = fp.constant[0], s1 = fp.constant[1], s2 = fp.constant[2];
	const float* __restrict Y0_d1 = Y0 + d1;
	const float* __restrict Y2_d1 = Y2 + d1;
	const float* __restrict Y1_d0 = Y1 + d0;
	const float* __restrict Y2_d0 = Y2 + d0;
	unsigned int k = fk0;
	auto scalarComp = [](bool constant, unsigned int kk, float slow, float a, float cvv, float c,
	                     float* __restrict X, float* __restrict F,
	                     const float* __restrict m, const float* __restrict vv,
	                     const float* __restrict uvv, const float* __restrict ufo, const float* __restrict ufn,
	                     const float* __restrict gf, float gfc) ENGINE_CPU_LAMBDA_INLINE {
		if (constant)
		{
			const float ag = UniformGf ? a : (a * gf[kk]);
			X[kk] = cvv * X[kk] + ag * c;
			return;
		}
		const float ag = slow * m[kk] * (UniformGf ? gfc : gf[kk]);
		const float fn = vv[kk] * F[kk] + ag * c;
		X[kk] = uvv[kk] * X[kk] - ufo[kk] * F[kk] + ufn[kk] * fn;
		F[kk] = fn;
	};
	auto scalarOne = [&](unsigned int kk, float y0s, float y1s) ENGINE_CPU_LAMBDA_INLINE {
		const float y0c = Y0[kk], y1c = Y1[kk], y2c = Y2[kk];
		const float c0 = ((y2c - Y2_d1[kk]) - y1c) + y1s;
		const float c1 = ((y0c - y0s) - y2c) + Y2_d0[kk];
		const float c2 = ((y1c - Y1_d0[kk]) - y0c) + Y0_d1[kk];
		scalarComp(s0, kk, slow0, a0, cvv0, c0, X0, F0, m0, vv0, uvv0, ufo0, ufn0, gf0, gfc0);
		scalarComp(s1, kk, slow1, a1, cvv1, c1, X1, F1, m1, vv1, uvv1, ufo1, ufn1, gf1, gfc1);
		scalarComp(s2, kk, slow2, a2, cvv2, c2, X2, F2, m2, vv2, uvv2, ufo2, ufn2, gf2, gfc2);
	};
	if constexpr (!IsCurr)
	{
		if (k == 0 && k < fk1 && !FirstInVector(fk1))
		{
			scalarOne(0, Y0[0], Y1[0]);
			k = 1;
		}
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		const float32x4_t vs0 = vdupq_n_f32(slow0), vs1 = vdupq_n_f32(slow1), vs2 = vdupq_n_f32(slow2);
		const float32x4_t va0 = vdupq_n_f32(a0), va1 = vdupq_n_f32(a1), va2 = vdupq_n_f32(a2);
		const float32x4_t vcvv0 = vdupq_n_f32(cvv0), vcvv1 = vdupq_n_f32(cvv1), vcvv2 = vdupq_n_f32(cvv2);
		const float32x4_t vgfc0 = vdupq_n_f32(gfc0), vgfc1 = vdupq_n_f32(gfc1), vgfc2 = vdupq_n_f32(gfc2);
		auto vecComp = [](bool constant, unsigned int kk, float32x4_t vs, float32x4_t va, float32x4_t vcvv, float32x4_t vgfc, float32x4_t c,
		                  float* __restrict X, float* __restrict F,
		                  const float* __restrict m, const float* __restrict vv,
		                  const float* __restrict uvv, const float* __restrict ufo, const float* __restrict ufn,
		                  const float* __restrict gf) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t x = vld1q_f32(X + kk);
			if (constant)
			{
				const float32x4_t ag = UniformGf ? va : vmulq_f32(va, vld1q_f32(gf + kk));
				vst1q_f32(X + kk, vaddq_f32(vmulq_f32(vcvv, x), vmulq_f32(ag, c)));
				return;
			}
			const float32x4_t ag = vmulq_f32(vmulq_f32(vs, vld1q_f32(m + kk)), UniformGf ? vgfc : vld1q_f32(gf + kk));
			const float32x4_t f = vld1q_f32(F + kk);
			const float32x4_t fn = vaddq_f32(vmulq_f32(vld1q_f32(vv + kk), f), vmulq_f32(ag, c));
			vst1q_f32(X + kk, vaddq_f32(vsubq_f32(vmulq_f32(vld1q_f32(uvv + kk), x), vmulq_f32(vld1q_f32(ufo + kk), f)), vmulq_f32(vld1q_f32(ufn + kk), fn)));
			vst1q_f32(F + kk, fn);
		};
		auto body = [&](unsigned int kk, float32x4_t y0c, float32x4_t y1c, float32x4_t y0_s, float32x4_t y1_s) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t y2c = vld1q_f32(Y2 + kk);
			const float32x4_t y2_d1 = vld1q_f32(Y2_d1 + kk);
			const float32x4_t y0_d1 = vld1q_f32(Y0_d1 + kk);
			const float32x4_t y2_d0 = vld1q_f32(Y2_d0 + kk);
			const float32x4_t y1_d0 = vld1q_f32(Y1_d0 + kk);

			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(y2c, y2_d1), y1c), y1_s);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(y0c, y0_s), y2c), y2_d0);
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(y1c, y1_d0), y0c), y0_d1);

			vecComp(s0, kk, vs0, va0, vcvv0, vgfc0, c0, X0, F0, m0, vv0, uvv0, ufo0, ufn0, gf0);
			vecComp(s1, kk, vs1, va1, vcvv1, vgfc1, c1, X1, F1, m1, vv1, uvv1, ufo1, ufn1, gf1);
			vecComp(s2, kk, vs2, va2, vcvv2, vgfc2, c2, X2, F2, m2, vv2, uvv2, ufo2, ufn2, gf2);
		};
		if constexpr (!IsCurr)
		{
			float32x4_t y0_prev = vdupq_n_f32(Y0[k > 0 ? k - 1 : 0]);
			float32x4_t y1_prev = vdupq_n_f32(Y1[k > 0 ? k - 1 : 0]);
			for (; k + 4 <= fk1; k += 4)
			{
				const float32x4_t y0c = vld1q_f32(Y0 + k);
				const float32x4_t y1c = vld1q_f32(Y1 + k);
				const float32x4_t y0_s = vextq_f32(y0_prev, y0c, 3);
				const float32x4_t y1_s = vextq_f32(y1_prev, y1c, 3);
				y0_prev = y0c;
				y1_prev = y1c;
				body(k, y0c, y1c, y0_s, y1_s);
			}
		}
		else
		{
			float32x4_t y0c = vld1q_f32(Y0 + k);
			float32x4_t y1c = vld1q_f32(Y1 + k);
			for (; k + 8 <= fk1; k += 4)
			{
				const float32x4_t y0n = vld1q_f32(Y0 + k + 4);
				const float32x4_t y1n = vld1q_f32(Y1 + k + 4);
				body(k, y0c, y1c, vextq_f32(y0c, y0n, 1), vextq_f32(y1c, y1n, 1));
				y0c = y0n;
				y1c = y1n;
			}
			if (k + 4 <= fk1)
			{
				body(k, y0c, y1c, vld1q_f32(Y0 + k + 1), vld1q_f32(Y1 + k + 1));
				k += 4;
			}
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, IsCurr ? Y0[k + 1] : Y0[k - 1], IsCurr ? Y1[k + 1] : Y1[k - 1]);
}

//! Fused 3-component MIXED update (per-component 2-bit code: 0=inert, 1=zero, 2=lossless, 3=lossy)
template <bool IsCurr, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateMixedFused(unsigned int fk0, unsigned int fk1,
                                                 float* __restrict X0, float* __restrict X1, float* __restrict X2,
                                                 const float* __restrict Y0, const float* __restrict Y1, const float* __restrict Y2,
                                                 ptrdiff_t d0, ptrdiff_t d1,
                                                 const Engine_CPU_Kernel::FastSeg& seg,
                                                 const float* __restrict gf0, const float* __restrict gf1, const float* __restrict gf2)
{
	const uint8_t m0 = seg.mask & 3u;
	const uint8_t m1 = (seg.mask >> 2) & 3u;
	const uint8_t m2 = (seg.mask >> 4) & 3u;
	const float a0 = seg.a[0], a1 = seg.a[1], a2 = seg.a[2];
	const float vv0 = seg.vv[0], vv1 = seg.vv[1], vv2 = seg.vv[2];
	const float* __restrict Y0_d1 = Y0 + d1;
	const float* __restrict Y2_d1 = Y2 + d1;
	const float* __restrict Y1_d0 = Y1 + d0;
	const float* __restrict Y2_d0 = Y2 + d0;
	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float y0s, float y1s) ENGINE_CPU_LAMBDA_INLINE {
		const float y0c = Y0[kk], y1c = Y1[kk], y2c = Y2[kk];
		if (m0 == 1) X0[kk] = 0.0f;
		else if (m0 >= 2)
		{
			const float c0 = ((y2c - Y2_d1[kk]) - y1c) + y1s;
			const float ag0 = UniformGf ? a0 : (a0 * gf0[kk]);
			X0[kk] = (m0 == 3 ? (vv0 * X0[kk]) : X0[kk]) + ag0 * c0;
		}
		if (m1 == 1) X1[kk] = 0.0f;
		else if (m1 >= 2)
		{
			const float c1 = ((y0c - y0s) - y2c) + Y2_d0[kk];
			const float ag1 = UniformGf ? a1 : (a1 * gf1[kk]);
			X1[kk] = (m1 == 3 ? (vv1 * X1[kk]) : X1[kk]) + ag1 * c1;
		}
		if (m2 == 1) X2[kk] = 0.0f;
		else if (m2 >= 2)
		{
			const float c2 = ((y1c - Y1_d0[kk]) - y0c) + Y0_d1[kk];
			const float ag2 = UniformGf ? a2 : (a2 * gf2[kk]);
			X2[kk] = (m2 == 3 ? (vv2 * X2[kk]) : X2[kk]) + ag2 * c2;
		}
	};
	if constexpr (!IsCurr)
	{
		if (k == 0 && k < fk1 && !FirstInVector(fk1))
		{
			scalarOne(0, Y0[0], Y1[0]);
			k = 1;
		}
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		const float32x4_t vzero = vdupq_n_f32(0.0f);
		const float32x4_t va0 = vdupq_n_f32(a0), va1 = vdupq_n_f32(a1), va2 = vdupq_n_f32(a2);
		const float32x4_t vvv0 = vdupq_n_f32(vv0), vvv1 = vdupq_n_f32(vv1), vvv2 = vdupq_n_f32(vv2);
		auto body = [&](unsigned int kk, float32x4_t y0c, float32x4_t y1c, float32x4_t y0_s, float32x4_t y1_s) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t y2c = vld1q_f32(Y2 + kk);
			if (m0 == 1) vst1q_f32(X0 + kk, vzero);
			else if (m0 >= 2)
			{
				const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(y2c, vld1q_f32(Y2_d1 + kk)), y1c), y1_s);
				const float32x4_t ag0 = UniformGf ? va0 : vmulq_f32(va0, vld1q_f32(gf0 + kk));
				float32x4_t r0 = vld1q_f32(X0 + kk);
				if (m0 == 3) r0 = vmulq_f32(vvv0, r0);
				vst1q_f32(X0 + kk, vaddq_f32(r0, vmulq_f32(ag0, c0)));
			}
			if (m1 == 1) vst1q_f32(X1 + kk, vzero);
			else if (m1 >= 2)
			{
				const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(y0c, y0_s), y2c), vld1q_f32(Y2_d0 + kk));
				const float32x4_t ag1 = UniformGf ? va1 : vmulq_f32(va1, vld1q_f32(gf1 + kk));
				float32x4_t r1 = vld1q_f32(X1 + kk);
				if (m1 == 3) r1 = vmulq_f32(vvv1, r1);
				vst1q_f32(X1 + kk, vaddq_f32(r1, vmulq_f32(ag1, c1)));
			}
			if (m2 == 1) vst1q_f32(X2 + kk, vzero);
			else if (m2 >= 2)
			{
				const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(y1c, vld1q_f32(Y1_d0 + kk)), y0c), vld1q_f32(Y0_d1 + kk));
				const float32x4_t ag2 = UniformGf ? va2 : vmulq_f32(va2, vld1q_f32(gf2 + kk));
				float32x4_t r2 = vld1q_f32(X2 + kk);
				if (m2 == 3) r2 = vmulq_f32(vvv2, r2);
				vst1q_f32(X2 + kk, vaddq_f32(r2, vmulq_f32(ag2, c2)));
			}
		};
		if constexpr (!IsCurr)
		{
			float32x4_t y0_prev = vdupq_n_f32(Y0[k > 0 ? k - 1 : 0]);
			float32x4_t y1_prev = vdupq_n_f32(Y1[k > 0 ? k - 1 : 0]);
			for (; k + 4 <= fk1; k += 4)
			{
				const float32x4_t y0c = vld1q_f32(Y0 + k);
				const float32x4_t y1c = vld1q_f32(Y1 + k);
				const float32x4_t y0_s = vextq_f32(y0_prev, y0c, 3);
				const float32x4_t y1_s = vextq_f32(y1_prev, y1c, 3);
				y0_prev = y0c;
				y1_prev = y1c;
				body(k, y0c, y1c, y0_s, y1_s);
			}
		}
		else
		{
			float32x4_t y0c = vld1q_f32(Y0 + k);
			float32x4_t y1c = vld1q_f32(Y1 + k);
			for (; k + 8 <= fk1; k += 4)
			{
				const float32x4_t y0n = vld1q_f32(Y0 + k + 4);
				const float32x4_t y1n = vld1q_f32(Y1 + k + 4);
				body(k, y0c, y1c, vextq_f32(y0c, y0n, 1), vextq_f32(y1c, y1n, 1));
				y0c = y0n;
				y1c = y1n;
			}
			if (k + 4 <= fk1)
			{
				body(k, y0c, y1c, vld1q_f32(Y0 + k + 1), vld1q_f32(Y1 + k + 1));
				k += 4;
			}
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, IsCurr ? Y0[k + 1] : Y0[k - 1], IsCurr ? Y1[k + 1] : Y1[k - 1]);
}

// ============================================================================
// Leaf fused 6-component V(s, m) + I(s-1, m) kernels (NOINLINE, compact ctx)
// ============================================================================

struct VILineCtx
{
	float* __restrict V0;
	float* __restrict V1;
	float* __restrict V2;
	const float* __restrict I0;
	const float* __restrict I1;
	const float* __restrict I2;
	const float* __restrict Vp0;
	const float* __restrict Vp1;
	const float* __restrict Vp2;
	float* __restrict Ip0;
	float* __restrict Ip1;
	float* __restrict Ip2;
	const float* __restrict I_mA;
	const float* __restrict I_mB;
	const float* __restrict Vp_mA;
	const float* __restrict Vp_mB;
	const float* __restrict gfv0;
	const float* __restrict gfv1;
	const float* __restrict gfv2;
	const float* __restrict gfi0;
	const float* __restrict gfi1;
	const float* __restrict gfi2;
	unsigned int nF;   //!< the cells of a line
};

template <bool LossyV, bool LossyI, bool SIsC0, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateVIFused(unsigned int fk0, unsigned int fk1,
                                              const VILineCtx& ctx,
                                              const Engine_CPU_Kernel::FastSeg& sv, const Engine_CPU_Kernel::FastSeg& si)
{
	float* __restrict V0 = ctx.V0; float* __restrict V1 = ctx.V1; float* __restrict V2 = ctx.V2;
	const float* __restrict I0 = ctx.I0; const float* __restrict I1 = ctx.I1; const float* __restrict I2 = ctx.I2;
	const float* __restrict Vp0 = ctx.Vp0; const float* __restrict Vp1 = ctx.Vp1; const float* __restrict Vp2 = ctx.Vp2;
	float* __restrict Ip0 = ctx.Ip0; float* __restrict Ip1 = ctx.Ip1; float* __restrict Ip2 = ctx.Ip2;
	const float* __restrict I_mA = ctx.I_mA; const float* __restrict I_mB = ctx.I_mB;
	const float* __restrict Vp_mA = ctx.Vp_mA; const float* __restrict Vp_mB = ctx.Vp_mB;
	const float* __restrict gfv0 = ctx.gfv0; const float* __restrict gfv1 = ctx.gfv1; const float* __restrict gfv2 = ctx.gfv2;
	const float* __restrict gfi0 = ctx.gfi0; const float* __restrict gfi1 = ctx.gfi1; const float* __restrict gfi2 = ctx.gfi2;

	const float av0 = sv.a[0], av1 = sv.a[1], av2 = sv.a[2];
	const float vvv0 = sv.vv[0], vvv1 = sv.vv[1], vvv2 = sv.vv[2];
	const float ai0 = si.a[0], ai1 = si.a[1], ai2 = si.a[2];
	const float vvi0 = si.vv[0], vvi1 = si.vv[1], vvi2 = si.vv[2];

	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float i0s, float i1s) ENGINE_CPU_LAMBDA_INLINE {
		const float i0c = I0[kk], i1c = I1[kk], i2c = I2[kk];
		const float ip0 = Ip0[kk], ip1 = Ip1[kk], ip2 = Ip2[kk];
		float cv0, cv1, cv2;
		if constexpr (SIsC0)
		{
			cv0 = ((i2c - I_mA[kk]) - i1c) + i1s;
			cv1 = ((i0c - i0s) - i2c) + ip2;
			cv2 = ((i1c - ip1) - i0c) + I_mB[kk];
		}
		else
		{
			cv0 = ((i2c - ip2) - i1c) + i1s;
			cv1 = ((i0c - i0s) - i2c) + I_mA[kk];
			cv2 = ((i1c - I_mB[kk]) - i0c) + ip0;
		}
		const float agv0 = UniformGf ? av0 : (av0 * gfv0[kk]);
		const float agv1 = UniformGf ? av1 : (av1 * gfv1[kk]);
		const float agv2 = UniformGf ? av2 : (av2 * gfv2[kk]);
		const float vn0 = (LossyV ? (vvv0 * V0[kk]) : V0[kk]) + agv0 * cv0;
		const float vn1 = (LossyV ? (vvv1 * V1[kk]) : V1[kk]) + agv1 * cv1;
		const float vn2 = (LossyV ? (vvv2 * V2[kk]) : V2[kk]) + agv2 * cv2;
		V0[kk] = vn0;
		V1[kk] = vn1;
		V2[kk] = vn2;

		const float vp0 = Vp0[kk], vp1 = Vp1[kk], vp2 = Vp2[kk];
		float ci0, ci1, ci2;
		if constexpr (SIsC0)
		{
			ci0 = ((vp2 - Vp_mA[kk]) - vp1) + Vp1[kk + 1];
			ci1 = ((vp0 - Vp0[kk + 1]) - vp2) + vn2;
			ci2 = ((vp1 - vn1) - vp0) + Vp_mB[kk];
		}
		else
		{
			ci0 = ((vp2 - vn2) - vp1) + Vp1[kk + 1];
			ci1 = ((vp0 - Vp0[kk + 1]) - vp2) + Vp_mA[kk];
			ci2 = ((vp1 - Vp_mB[kk]) - vp0) + vn0;
		}
		const float agi0 = UniformGf ? ai0 : (ai0 * gfi0[kk]);
		const float agi1 = UniformGf ? ai1 : (ai1 * gfi1[kk]);
		const float agi2 = UniformGf ? ai2 : (ai2 * gfi2[kk]);
		Ip0[kk] = (LossyI ? (vvi0 * ip0) : ip0) + agi0 * ci0;
		Ip1[kk] = (LossyI ? (vvi1 * ip1) : ip1) + agi1 * ci1;
		Ip2[kk] = (LossyI ? (vvi2 * ip2) : ip2) + agi2 * ci2;
	};
	if (k == 0 && k < fk1 && !FirstInVector(fk1))
	{
		scalarOne(0, I0[0], I1[0]);
		k = 1;
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		const float32x4_t v_av = {av0, av1, av2, 0.0f};
		const float32x4_t v_vvv = {vvv0, vvv1, vvv2, 0.0f};
		const float32x4_t v_ai = {ai0, ai1, ai2, 0.0f};
		const float32x4_t v_vvi = {vvi0, vvi1, vvi2, 0.0f};

		float32x4_t i0_prev = vdupq_n_f32(I0[k > 0 ? k - 1 : 0]);
		float32x4_t i1_prev = vdupq_n_f32(I1[k > 0 ? k - 1 : 0]);
		float32x4_t vp0c = vld1q_f32(Vp0 + k);
		float32x4_t vp1c = vld1q_f32(Vp1 + k);

		auto step = [&](auto cells, unsigned int kk, float32x4_t vp0_cur, float32x4_t vp1_cur, float32x4_t vp0_zp, float32x4_t vp1_zp) ENGINE_CPU_LAMBDA_INLINE {
			constexpr int N = decltype(cells)::value;
			const float32x4_t i0c = vld1q_f32(I0 + kk);
			const float32x4_t i1c = vld1q_f32(I1 + kk);
			const float32x4_t i2c = vld1q_f32(I2 + kk);
			const float32x4_t i0_zm = vextq_f32(i0_prev, i0c, 3);
			const float32x4_t i1_zm = vextq_f32(i1_prev, i1c, 3);
			i0_prev = i0c;
			i1_prev = i1c;

			const float32x4_t imA = vld1q_f32(I_mA + kk);
			const float32x4_t imB = vld1q_f32(I_mB + kk);
			const float32x4_t ip0 = vld1q_f32(Ip0 + kk);
			const float32x4_t ip1 = vld1q_f32(Ip1 + kk);
			const float32x4_t ip2 = vld1q_f32(Ip2 + kk);

			float32x4_t cv0, cv1, cv2;
			if constexpr (SIsC0)
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, imA), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), ip2);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, ip1), i0c), imB);
			}
			else
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, ip2), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), imA);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, imB), i0c), ip0);
			}

			const float32x4_t agcv0 = UniformGf ? vmulq_laneq_f32(cv0, v_av, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv0 + kk), v_av, 0), cv0);
			const float32x4_t agcv1 = UniformGf ? vmulq_laneq_f32(cv1, v_av, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv1 + kk), v_av, 1), cv1);
			const float32x4_t agcv2 = UniformGf ? vmulq_laneq_f32(cv2, v_av, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv2 + kk), v_av, 2), cv2);

			float32x4_t rv0 = vld1q_f32(V0 + kk);
			float32x4_t rv1 = vld1q_f32(V1 + kk);
			float32x4_t rv2 = vld1q_f32(V2 + kk);
			if constexpr (LossyV)
			{
				rv0 = vmulq_laneq_f32(rv0, v_vvv, 0);
				rv1 = vmulq_laneq_f32(rv1, v_vvv, 1);
				rv2 = vmulq_laneq_f32(rv2, v_vvv, 2);
			}
			const float32x4_t vn0 = vaddq_f32(rv0, agcv0);
			const float32x4_t vn1 = vaddq_f32(rv1, agcv1);
			const float32x4_t vn2 = vaddq_f32(rv2, agcv2);
			StoreN<N>(V0 + kk, vn0);
			StoreN<N>(V1 + kk, vn1);
			StoreN<N>(V2 + kk, vn2);

			const float32x4_t vp2c = vld1q_f32(Vp2 + kk);
			const float32x4_t vpmA = vld1q_f32(Vp_mA + kk);
			const float32x4_t vpmB = vld1q_f32(Vp_mB + kk);

			float32x4_t ci0, ci1, ci2;
			if constexpr (SIsC0)
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vpmA), vp1_cur), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vn2);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vn1), vp0_cur), vpmB);
			}
			else
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vn2), vp1_cur), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vpmA);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vpmB), vp0_cur), vn0);
			}

			const float32x4_t agci0 = UniformGf ? vmulq_laneq_f32(ci0, v_ai, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi0 + kk), v_ai, 0), ci0);
			const float32x4_t agci1 = UniformGf ? vmulq_laneq_f32(ci1, v_ai, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi1 + kk), v_ai, 1), ci1);
			const float32x4_t agci2 = UniformGf ? vmulq_laneq_f32(ci2, v_ai, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi2 + kk), v_ai, 2), ci2);

			float32x4_t ri0 = ip0, ri1 = ip1, ri2 = ip2;
			if constexpr (LossyI)
			{
				ri0 = vmulq_laneq_f32(ri0, v_vvi, 0);
				ri1 = vmulq_laneq_f32(ri1, v_vvi, 1);
				ri2 = vmulq_laneq_f32(ri2, v_vvi, 2);
			}
			StoreN<N>(Ip0 + kk, vaddq_f32(ri0, agci0));
			StoreN<N>(Ip1 + kk, vaddq_f32(ri1, agci1));
			StoreN<N>(Ip2 + kk, vaddq_f32(ri2, agci2));
		};

		for (; k + 12 <= fk1; k += 8)
		{
			const float32x4_t vp0m = vld1q_f32(Vp0 + k + 4);
			const float32x4_t vp1m = vld1q_f32(Vp1 + k + 4);
			step(std::integral_constant<int, 4>(), k, vp0c, vp1c, vextq_f32(vp0c, vp0m, 1), vextq_f32(vp1c, vp1m, 1));
			const float32x4_t vp0n = vld1q_f32(Vp0 + k + 8);
			const float32x4_t vp1n = vld1q_f32(Vp1 + k + 8);
			step(std::integral_constant<int, 4>(), k + 4, vp0m, vp1m, vextq_f32(vp0m, vp0n, 1), vextq_f32(vp1m, vp1n, 1));
			vp0c = vp0n;
			vp1c = vp1n;
		}
		for (; k + 8 <= fk1; k += 4)
		{
			const float32x4_t vp0n = vld1q_f32(Vp0 + k + 4);
			const float32x4_t vp1n = vld1q_f32(Vp1 + k + 4);
			step(std::integral_constant<int, 4>(), k, vp0c, vp1c, vextq_f32(vp0c, vp0n, 1), vextq_f32(vp1c, vp1n, 1));
			vp0c = vp0n;
			vp1c = vp1n;
		}
		if (k + 4 <= fk1)
		{
			step(std::integral_constant<int, 4>(), k, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			k += 4;
		}
		// the last 2 or 3 cells, if the vector and its upper neighbours are within the line
		if (k + 2 <= fk1 && k + 5 <= ctx.nF)
		{
			vp0c = vld1q_f32(Vp0 + k);
			vp1c = vld1q_f32(Vp1 + k);
			if (fk1 - k == 3)
				step(std::integral_constant<int, 3>(), k, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			else
				step(std::integral_constant<int, 2>(), k, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			k = fk1;
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, I0[k - 1], I1[k - 1]);
}

//! Fused 6-component V(s, m) + I(s-1, m) kernel for 3-flux UPML slabs (maskV == maskI == 7)
template <int Slab, bool SIsC0, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateVIUpml3Fused(unsigned int fk0, unsigned int fk1,
                                                   const VILineCtx& ctx,
                                                   const Engine_CPU_Kernel::FastSeg& sv, const Engine_CPU_Kernel::FastSeg& si,
                                                   const Engine_CPU_Kernel::FastUpml& upv, const Engine_CPU_Kernel::FastUpml& upi,
                                                   float* __restrict const Fv[3], float* __restrict const Fi[3])
{
	float* __restrict V0 = ctx.V0; float* __restrict V1 = ctx.V1; float* __restrict V2 = ctx.V2;
	const float* __restrict I0 = ctx.I0; const float* __restrict I1 = ctx.I1; const float* __restrict I2 = ctx.I2;
	const float* __restrict Vp0 = ctx.Vp0; const float* __restrict Vp1 = ctx.Vp1; const float* __restrict Vp2 = ctx.Vp2;
	float* __restrict Ip0 = ctx.Ip0; float* __restrict Ip1 = ctx.Ip1; float* __restrict Ip2 = ctx.Ip2;
	const float* __restrict I_mA = ctx.I_mA; const float* __restrict I_mB = ctx.I_mB;
	const float* __restrict Vp_mA = ctx.Vp_mA; const float* __restrict Vp_mB = ctx.Vp_mB;
	const float* __restrict gfv0 = ctx.gfv0; const float* __restrict gfv1 = ctx.gfv1; const float* __restrict gfv2 = ctx.gfv2;
	const float* __restrict gfi0 = ctx.gfi0; const float* __restrict gfi1 = ctx.gfi1; const float* __restrict gfi2 = ctx.gfi2;
	float* __restrict Fv0 = Fv[0]; float* __restrict Fv1 = Fv[1]; float* __restrict Fv2 = Fv[2];
	float* __restrict Fi0 = Fi[0]; float* __restrict Fi1 = Fi[1]; float* __restrict Fi2 = Fi[2];

	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float i0s, float i1s) ENGINE_CPU_LAMBDA_INLINE {
		const float i0c = I0[kk], i1c = I1[kk], i2c = I2[kk];
		const float ip0 = Ip0[kk], ip1 = Ip1[kk], ip2 = Ip2[kk];
		float cv0, cv1, cv2;
		if constexpr (SIsC0)
		{
			cv0 = ((i2c - I_mA[kk]) - i1c) + i1s;
			cv1 = ((i0c - i0s) - i2c) + ip2;
			cv2 = ((i1c - ip1) - i0c) + I_mB[kk];
		}
		else
		{
			cv0 = ((i2c - ip2) - i1c) + i1s;
			cv1 = ((i0c - i0s) - i2c) + I_mA[kk];
			cv2 = ((i1c - I_mB[kk]) - i0c) + ip0;
		}
		const float agv0 = UniformGf ? sv.a[0] : (sv.a[0] * gfv0[kk]);
		const float agv1 = UniformGf ? sv.a[1] : (sv.a[1] * gfv1[kk]);
		const float agv2 = UniformGf ? sv.a[2] : (sv.a[2] * gfv2[kk]);
		const float fnv0 = sv.vv[0] * Fv0[kk] + agv0 * cv0;
		const float vn0 = upv.uvv[0] * V0[kk] - upv.ufo[0] * Fv0[kk] + upv.ufn[0] * fnv0;
		Fv0[kk] = fnv0; V0[kk] = vn0;
		const float fnv1 = sv.vv[1] * Fv1[kk] + agv1 * cv1;
		const float vn1 = upv.uvv[1] * V1[kk] - upv.ufo[1] * Fv1[kk] + upv.ufn[1] * fnv1;
		Fv1[kk] = fnv1; V1[kk] = vn1;
		const float fnv2 = sv.vv[2] * Fv2[kk] + agv2 * cv2;
		const float vn2 = upv.uvv[2] * V2[kk] - upv.ufo[2] * Fv2[kk] + upv.ufn[2] * fnv2;
		Fv2[kk] = fnv2; V2[kk] = vn2;

		const float vp0 = Vp0[kk], vp1 = Vp1[kk], vp2 = Vp2[kk];
		float ci0, ci1, ci2;
		if constexpr (SIsC0)
		{
			ci0 = ((vp2 - Vp_mA[kk]) - vp1) + Vp1[kk + 1];
			ci1 = ((vp0 - Vp0[kk + 1]) - vp2) + vn2;
			ci2 = ((vp1 - vn1) - vp0) + Vp_mB[kk];
		}
		else
		{
			ci0 = ((vp2 - vn2) - vp1) + Vp1[kk + 1];
			ci1 = ((vp0 - Vp0[kk + 1]) - vp2) + Vp_mA[kk];
			ci2 = ((vp1 - Vp_mB[kk]) - vp0) + vn0;
		}
		const float agi0 = UniformGf ? si.a[0] : (si.a[0] * gfi0[kk]);
		const float agi1 = UniformGf ? si.a[1] : (si.a[1] * gfi1[kk]);
		const float agi2 = UniformGf ? si.a[2] : (si.a[2] * gfi2[kk]);
		const float fni0 = si.vv[0] * Fi0[kk] + agi0 * ci0;
		Ip0[kk] = upi.uvv[0] * ip0 - upi.ufo[0] * Fi0[kk] + upi.ufn[0] * fni0;
		Fi0[kk] = fni0;
		const float fni1 = si.vv[1] * Fi1[kk] + agi1 * ci1;
		Ip1[kk] = upi.uvv[1] * ip1 - upi.ufo[1] * Fi1[kk] + upi.ufn[1] * fni1;
		Fi1[kk] = fni1;
		const float fni2 = si.vv[2] * Fi2[kk] + agi2 * ci2;
		Ip2[kk] = upi.uvv[2] * ip2 - upi.ufo[2] * Fi2[kk] + upi.ufn[2] * fni2;
		Fi2[kk] = fni2;
	};
	if (k == 0 && k < fk1 && !FirstInVector(fk1))
	{
		scalarOne(0, I0[0], I1[0]);
		k = 1;
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		// Direct 128-bit vector loads from padded 4-float arrays -> 10 NEON regs, zero prologue spills
		const float32x4_t v_av   = vld1q_f32(sv.a);
		const float32x4_t v_vvv  = vld1q_f32(sv.vv);
		const float32x4_t v_uvvv = vld1q_f32(upv.uvv);
		const float32x4_t v_ufov = vld1q_f32(upv.ufo);
		const float32x4_t v_ufnv = vld1q_f32(upv.ufn);

		const float32x4_t v_ai   = vld1q_f32(si.a);
		const float32x4_t v_vvi  = vld1q_f32(si.vv);
		const float32x4_t v_uvvi = vld1q_f32(upi.uvv);
		const float32x4_t v_ufoi = vld1q_f32(upi.ufo);
		const float32x4_t v_ufni = vld1q_f32(upi.ufn);

		float32x4_t i0_prev = vdupq_n_f32(I0[k > 0 ? k - 1 : 0]);
		float32x4_t i1_prev = vdupq_n_f32(I1[k > 0 ? k - 1 : 0]);
		float32x4_t vp0c = vld1q_f32(Vp0 + k);
		float32x4_t vp1c = vld1q_f32(Vp1 + k);

		auto step = [&](auto cells, unsigned int kk, float32x4_t vp0_cur, float32x4_t vp1_cur, float32x4_t vp0_zp, float32x4_t vp1_zp) ENGINE_CPU_LAMBDA_INLINE {
			constexpr int N = decltype(cells)::value;
			const float32x4_t i0c = vld1q_f32(I0 + kk);
			const float32x4_t i1c = vld1q_f32(I1 + kk);
			const float32x4_t i2c = vld1q_f32(I2 + kk);
			const float32x4_t i0_zm = vextq_f32(i0_prev, i0c, 3);
			const float32x4_t i1_zm = vextq_f32(i1_prev, i1c, 3);
			i0_prev = i0c;
			i1_prev = i1c;

			const float32x4_t imA = vld1q_f32(I_mA + kk);
			const float32x4_t imB = vld1q_f32(I_mB + kk);
			const float32x4_t ip0 = vld1q_f32(Ip0 + kk);
			const float32x4_t ip1 = vld1q_f32(Ip1 + kk);
			const float32x4_t ip2 = vld1q_f32(Ip2 + kk);

			float32x4_t cv0, cv1, cv2;
			if constexpr (SIsC0)
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, imA), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), ip2);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, ip1), i0c), imB);
			}
			else
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, ip2), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), imA);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, imB), i0c), ip0);
			}

			const float32x4_t agcv0 = UniformGf ? vmulq_laneq_f32(cv0, v_av, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv0 + kk), v_av, 0), cv0);
			const float32x4_t agcv1 = UniformGf ? vmulq_laneq_f32(cv1, v_av, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv1 + kk), v_av, 1), cv1);
			const float32x4_t agcv2 = UniformGf ? vmulq_laneq_f32(cv2, v_av, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv2 + kk), v_av, 2), cv2);

			const float32x4_t fv0 = LoadN<N>(Fv0 + kk);
			const float32x4_t fnv0 = vaddq_f32(SlabFlux<Slab, 0>::MulVV ? vmulq_laneq_f32(fv0, v_vvv, 0) : fv0, agcv0);
			const float32x4_t vn0 = vaddq_f32(vsubq_f32((SlabFlux<Slab, 0>::MulUVV ? vmulq_laneq_f32(vld1q_f32(V0 + kk), v_uvvv, 0) : vld1q_f32(V0 + kk)), vmulq_laneq_f32(fv0, v_ufov, 0)), vmulq_laneq_f32(fnv0, v_ufnv, 0));
			StoreN<N>(V0 + kk, vn0);
			StoreN<N>(Fv0 + kk, fnv0);

			const float32x4_t fv1 = LoadN<N>(Fv1 + kk);
			const float32x4_t fnv1 = vaddq_f32(SlabFlux<Slab, 1>::MulVV ? vmulq_laneq_f32(fv1, v_vvv, 1) : fv1, agcv1);
			const float32x4_t vn1 = vaddq_f32(vsubq_f32((SlabFlux<Slab, 1>::MulUVV ? vmulq_laneq_f32(vld1q_f32(V1 + kk), v_uvvv, 1) : vld1q_f32(V1 + kk)), vmulq_laneq_f32(fv1, v_ufov, 1)), vmulq_laneq_f32(fnv1, v_ufnv, 1));
			StoreN<N>(V1 + kk, vn1);
			StoreN<N>(Fv1 + kk, fnv1);

			const float32x4_t fv2 = LoadN<N>(Fv2 + kk);
			const float32x4_t fnv2 = vaddq_f32(SlabFlux<Slab, 2>::MulVV ? vmulq_laneq_f32(fv2, v_vvv, 2) : fv2, agcv2);
			const float32x4_t vn2 = vaddq_f32(vsubq_f32((SlabFlux<Slab, 2>::MulUVV ? vmulq_laneq_f32(vld1q_f32(V2 + kk), v_uvvv, 2) : vld1q_f32(V2 + kk)), vmulq_laneq_f32(fv2, v_ufov, 2)), vmulq_laneq_f32(fnv2, v_ufnv, 2));
			StoreN<N>(V2 + kk, vn2);
			StoreN<N>(Fv2 + kk, fnv2);

			const float32x4_t vp2c = vld1q_f32(Vp2 + kk);
			const float32x4_t vpmA = vld1q_f32(Vp_mA + kk);
			const float32x4_t vpmB = vld1q_f32(Vp_mB + kk);

			float32x4_t ci0, ci1, ci2;
			if constexpr (SIsC0)
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vpmA), vp1_cur), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vn2);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vn1), vp0_cur), vpmB);
			}
			else
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vn2), vp1_cur), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vpmA);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vpmB), vp0_cur), vn0);
			}

			const float32x4_t agci0 = UniformGf ? vmulq_laneq_f32(ci0, v_ai, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi0 + kk), v_ai, 0), ci0);
			const float32x4_t agci1 = UniformGf ? vmulq_laneq_f32(ci1, v_ai, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi1 + kk), v_ai, 1), ci1);
			const float32x4_t agci2 = UniformGf ? vmulq_laneq_f32(ci2, v_ai, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi2 + kk), v_ai, 2), ci2);

			const float32x4_t fi0 = LoadN<N>(Fi0 + kk);
			const float32x4_t fni0 = vaddq_f32(SlabFlux<Slab, 0>::MulVV ? vmulq_laneq_f32(fi0, v_vvi, 0) : fi0, agci0);
			StoreN<N>(Ip0 + kk, vaddq_f32(vsubq_f32((SlabFlux<Slab, 0>::MulUVV ? vmulq_laneq_f32(ip0, v_uvvi, 0) : ip0), vmulq_laneq_f32(fi0, v_ufoi, 0)), vmulq_laneq_f32(fni0, v_ufni, 0)));
			StoreN<N>(Fi0 + kk, fni0);

			const float32x4_t fi1 = LoadN<N>(Fi1 + kk);
			const float32x4_t fni1 = vaddq_f32(SlabFlux<Slab, 1>::MulVV ? vmulq_laneq_f32(fi1, v_vvi, 1) : fi1, agci1);
			StoreN<N>(Ip1 + kk, vaddq_f32(vsubq_f32((SlabFlux<Slab, 1>::MulUVV ? vmulq_laneq_f32(ip1, v_uvvi, 1) : ip1), vmulq_laneq_f32(fi1, v_ufoi, 1)), vmulq_laneq_f32(fni1, v_ufni, 1)));
			StoreN<N>(Fi1 + kk, fni1);

			const float32x4_t fi2 = LoadN<N>(Fi2 + kk);
			const float32x4_t fni2 = vaddq_f32(SlabFlux<Slab, 2>::MulVV ? vmulq_laneq_f32(fi2, v_vvi, 2) : fi2, agci2);
			StoreN<N>(Ip2 + kk, vaddq_f32(vsubq_f32((SlabFlux<Slab, 2>::MulUVV ? vmulq_laneq_f32(ip2, v_uvvi, 2) : ip2), vmulq_laneq_f32(fi2, v_ufoi, 2)), vmulq_laneq_f32(fni2, v_ufni, 2)));
			StoreN<N>(Fi2 + kk, fni2);
		};

		for (; k + 8 <= fk1; k += 4)
		{
			const float32x4_t vp0n = vld1q_f32(Vp0 + k + 4);
			const float32x4_t vp1n = vld1q_f32(Vp1 + k + 4);
			step(std::integral_constant<int, 4>(), k, vp0c, vp1c, vextq_f32(vp0c, vp0n, 1), vextq_f32(vp1c, vp1n, 1));
			vp0c = vp0n;
			vp1c = vp1n;
		}
		if (k + 4 <= fk1)
		{
			step(std::integral_constant<int, 4>(), k, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			k += 4;
		}
		// the last 2 or 3 cells, if the vector and its upper neighbours are within the line
		if (k + 2 <= fk1 && k + 5 <= ctx.nF)
		{
			vp0c = vld1q_f32(Vp0 + k);
			vp1c = vld1q_f32(Vp1 + k);
			if (fk1 - k == 3)
				step(std::integral_constant<int, 3>(), k, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			else
				step(std::integral_constant<int, 2>(), k, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			k = fk1;
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, I0[k - 1], I1[k - 1]);
}

//! Fused 6-component V(s, m) + I(s-1, m) kernel for single-flux UPML slabs (maskV == maskI == (1<<FluxComp))
template <int FluxComp, bool SIsC0, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateVIUpml1Fused(unsigned int fk0, unsigned int fk1,
                                                   const VILineCtx& ctx,
                                                   const Engine_CPU_Kernel::FastSeg& sv, const Engine_CPU_Kernel::FastSeg& si,
                                                   const Engine_CPU_Kernel::FastUpml& upv, const Engine_CPU_Kernel::FastUpml& upi,
                                                   float* __restrict Fv, float* __restrict Fi)
{
	float* __restrict V0 = ctx.V0; float* __restrict V1 = ctx.V1; float* __restrict V2 = ctx.V2;
	const float* __restrict I0 = ctx.I0; const float* __restrict I1 = ctx.I1; const float* __restrict I2 = ctx.I2;
	const float* __restrict Vp0 = ctx.Vp0; const float* __restrict Vp1 = ctx.Vp1; const float* __restrict Vp2 = ctx.Vp2;
	float* __restrict Ip0 = ctx.Ip0; float* __restrict Ip1 = ctx.Ip1; float* __restrict Ip2 = ctx.Ip2;
	const float* __restrict I_mA = ctx.I_mA; const float* __restrict I_mB = ctx.I_mB;
	const float* __restrict Vp_mA = ctx.Vp_mA; const float* __restrict Vp_mB = ctx.Vp_mB;
	const float* __restrict gfv0 = ctx.gfv0; const float* __restrict gfv1 = ctx.gfv1; const float* __restrict gfv2 = ctx.gfv2;
	const float* __restrict gfi0 = ctx.gfi0; const float* __restrict gfi1 = ctx.gfi1; const float* __restrict gfi2 = ctx.gfi2;

	const float av0 = sv.a[0], av1 = sv.a[1], av2 = sv.a[2];
	const float vvv0 = sv.vv[0], vvv1 = sv.vv[1], vvv2 = sv.vv[2];
	const float uvv_v = upv.uvv[FluxComp], ufo_v = upv.ufo[FluxComp], ufn_v = upv.ufn[FluxComp];
	const float ai0 = si.a[0], ai1 = si.a[1], ai2 = si.a[2];
	const float vvi0 = si.vv[0], vvi1 = si.vv[1], vvi2 = si.vv[2];
	const float uvv_i = upi.uvv[FluxComp], ufo_i = upi.ufo[FluxComp], ufn_i = upi.ufn[FluxComp];

	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float i0s, float i1s) ENGINE_CPU_LAMBDA_INLINE {
		const float i0c = I0[kk], i1c = I1[kk], i2c = I2[kk];
		const float ip0 = Ip0[kk], ip1 = Ip1[kk], ip2 = Ip2[kk];
		float cv0, cv1, cv2;
		if constexpr (SIsC0)
		{
			cv0 = ((i2c - I_mA[kk]) - i1c) + i1s;
			cv1 = ((i0c - i0s) - i2c) + ip2;
			cv2 = ((i1c - ip1) - i0c) + I_mB[kk];
		}
		else
		{
			cv0 = ((i2c - ip2) - i1c) + i1s;
			cv1 = ((i0c - i0s) - i2c) + I_mA[kk];
			cv2 = ((i1c - I_mB[kk]) - i0c) + ip0;
		}
		const float agv0 = UniformGf ? av0 : (av0 * gfv0[kk]);
		const float agv1 = UniformGf ? av1 : (av1 * gfv1[kk]);
		const float agv2 = UniformGf ? av2 : (av2 * gfv2[kk]);
		float vn0, vn1, vn2;
		if constexpr (FluxComp == 0) { const float fn = vvv0 * Fv[kk] + agv0 * cv0; vn0 = uvv_v * V0[kk] - ufo_v * Fv[kk] + ufn_v * fn; Fv[kk] = fn; }
		else                         { vn0 = vvv0 * V0[kk] + agv0 * cv0; }
		if constexpr (FluxComp == 1) { const float fn = vvv1 * Fv[kk] + agv1 * cv1; vn1 = uvv_v * V1[kk] - ufo_v * Fv[kk] + ufn_v * fn; Fv[kk] = fn; }
		else                         { vn1 = vvv1 * V1[kk] + agv1 * cv1; }
		if constexpr (FluxComp == 2) { const float fn = vvv2 * Fv[kk] + agv2 * cv2; vn2 = uvv_v * V2[kk] - ufo_v * Fv[kk] + ufn_v * fn; Fv[kk] = fn; }
		else                         { vn2 = vvv2 * V2[kk] + agv2 * cv2; }
		V0[kk] = vn0; V1[kk] = vn1; V2[kk] = vn2;

		const float vp0 = Vp0[kk], vp1 = Vp1[kk], vp2 = Vp2[kk];
		float ci0, ci1, ci2;
		if constexpr (SIsC0)
		{
			ci0 = ((vp2 - Vp_mA[kk]) - vp1) + Vp1[kk + 1];
			ci1 = ((vp0 - Vp0[kk + 1]) - vp2) + vn2;
			ci2 = ((vp1 - vn1) - vp0) + Vp_mB[kk];
		}
		else
		{
			ci0 = ((vp2 - vn2) - vp1) + Vp1[kk + 1];
			ci1 = ((vp0 - Vp0[kk + 1]) - vp2) + Vp_mA[kk];
			ci2 = ((vp1 - Vp_mB[kk]) - vp0) + vn0;
		}
		const float agi0 = UniformGf ? ai0 : (ai0 * gfi0[kk]);
		const float agi1 = UniformGf ? ai1 : (ai1 * gfi1[kk]);
		const float agi2 = UniformGf ? ai2 : (ai2 * gfi2[kk]);
		if constexpr (FluxComp == 0) { const float fn = vvi0 * Fi[kk] + agi0 * ci0; Ip0[kk] = uvv_i * ip0 - ufo_i * Fi[kk] + ufn_i * fn; Fi[kk] = fn; }
		else                         { Ip0[kk] = vvi0 * ip0 + agi0 * ci0; }
		if constexpr (FluxComp == 1) { const float fn = vvi1 * Fi[kk] + agi1 * ci1; Ip1[kk] = uvv_i * ip1 - ufo_i * Fi[kk] + ufn_i * fn; Fi[kk] = fn; }
		else                         { Ip1[kk] = vvi1 * ip1 + agi1 * ci1; }
		if constexpr (FluxComp == 2) { const float fn = vvi2 * Fi[kk] + agi2 * ci2; Ip2[kk] = uvv_i * ip2 - ufo_i * Fi[kk] + ufn_i * fn; Fi[kk] = fn; }
		else                         { Ip2[kk] = vvi2 * ip2 + agi2 * ci2; }
	};
	if (k == 0 && k < fk1 && !FirstInVector(fk1))
	{
		scalarOne(0, I0[0], I1[0]);
		k = 1;
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		const float32x4_t v_av = {av0, av1, av2, 0.0f};
		const float32x4_t v_vvv = {vvv0, vvv1, vvv2, 0.0f};
		const float32x4_t v_ai = {ai0, ai1, ai2, 0.0f};
		const float32x4_t v_vvi = {vvi0, vvi1, vvi2, 0.0f};
		const float32x4_t v_uv = {uvv_v, ufo_v, ufn_v, 0.0f};
		const float32x4_t v_ui = {uvv_i, ufo_i, ufn_i, 0.0f};

		float32x4_t i0_prev = vdupq_n_f32(I0[k > 0 ? k - 1 : 0]);
		float32x4_t i1_prev = vdupq_n_f32(I1[k > 0 ? k - 1 : 0]);
		float32x4_t vp0c = vld1q_f32(Vp0 + k);
		float32x4_t vp1c = vld1q_f32(Vp1 + k);

		auto step = [&](unsigned int kk, float32x4_t vp0_zp, float32x4_t vp1_zp) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t i0c = vld1q_f32(I0 + kk);
			const float32x4_t i1c = vld1q_f32(I1 + kk);
			const float32x4_t i2c = vld1q_f32(I2 + kk);
			const float32x4_t i0_zm = vextq_f32(i0_prev, i0c, 3);
			const float32x4_t i1_zm = vextq_f32(i1_prev, i1c, 3);
			i0_prev = i0c;
			i1_prev = i1c;

			const float32x4_t imA = vld1q_f32(I_mA + kk);
			const float32x4_t imB = vld1q_f32(I_mB + kk);
			const float32x4_t ip0 = vld1q_f32(Ip0 + kk);
			const float32x4_t ip1 = vld1q_f32(Ip1 + kk);
			const float32x4_t ip2 = vld1q_f32(Ip2 + kk);

			float32x4_t cv0, cv1, cv2;
			if constexpr (SIsC0)
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, imA), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), ip2);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, ip1), i0c), imB);
			}
			else
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, ip2), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), imA);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, imB), i0c), ip0);
			}

			const float32x4_t agcv0 = UniformGf ? vmulq_laneq_f32(cv0, v_av, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv0 + kk), v_av, 0), cv0);
			const float32x4_t agcv1 = UniformGf ? vmulq_laneq_f32(cv1, v_av, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv1 + kk), v_av, 1), cv1);
			const float32x4_t agcv2 = UniformGf ? vmulq_laneq_f32(cv2, v_av, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv2 + kk), v_av, 2), cv2);

			const float32x4_t rv0 = vld1q_f32(V0 + kk);
			const float32x4_t rv1 = vld1q_f32(V1 + kk);
			const float32x4_t rv2 = vld1q_f32(V2 + kk);
			float32x4_t vn0, vn1, vn2;
			if constexpr (FluxComp == 0)
			{
				const float32x4_t fv = vld1q_f32(Fv + kk);
				const float32x4_t fn = vaddq_f32(vmulq_laneq_f32(fv, v_vvv, 0), agcv0);
				vn0 = vaddq_f32(vsubq_f32(vmulq_laneq_f32(rv0, v_uv, 0), vmulq_laneq_f32(fv, v_uv, 1)), vmulq_laneq_f32(fn, v_uv, 2));
				vst1q_f32(Fv + kk, fn);
			}
			else
				vn0 = vaddq_f32(vmulq_laneq_f32(rv0, v_vvv, 0), agcv0);

			if constexpr (FluxComp == 1)
			{
				const float32x4_t fv = vld1q_f32(Fv + kk);
				const float32x4_t fn = vaddq_f32(vmulq_laneq_f32(fv, v_vvv, 1), agcv1);
				vn1 = vaddq_f32(vsubq_f32(vmulq_laneq_f32(rv1, v_uv, 0), vmulq_laneq_f32(fv, v_uv, 1)), vmulq_laneq_f32(fn, v_uv, 2));
				vst1q_f32(Fv + kk, fn);
			}
			else
				vn1 = vaddq_f32(vmulq_laneq_f32(rv1, v_vvv, 1), agcv1);

			if constexpr (FluxComp == 2)
			{
				const float32x4_t fv = vld1q_f32(Fv + kk);
				const float32x4_t fn = vaddq_f32(vmulq_laneq_f32(fv, v_vvv, 2), agcv2);
				vn2 = vaddq_f32(vsubq_f32(vmulq_laneq_f32(rv2, v_uv, 0), vmulq_laneq_f32(fv, v_uv, 1)), vmulq_laneq_f32(fn, v_uv, 2));
				vst1q_f32(Fv + kk, fn);
			}
			else
				vn2 = vaddq_f32(vmulq_laneq_f32(rv2, v_vvv, 2), agcv2);

			vst1q_f32(V0 + kk, vn0);
			vst1q_f32(V1 + kk, vn1);
			vst1q_f32(V2 + kk, vn2);

			const float32x4_t vp2c = vld1q_f32(Vp2 + kk);
			const float32x4_t vpmA = vld1q_f32(Vp_mA + kk);
			const float32x4_t vpmB = vld1q_f32(Vp_mB + kk);

			float32x4_t ci0, ci1, ci2;
			if constexpr (SIsC0)
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vpmA), vp1c), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0c, vp0_zp), vp2c), vn2);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1c, vn1), vp0c), vpmB);
			}
			else
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vn2), vp1c), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0c, vp0_zp), vp2c), vpmA);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1c, vpmB), vp0c), vn0);
			}

			const float32x4_t agci0 = UniformGf ? vmulq_laneq_f32(ci0, v_ai, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi0 + kk), v_ai, 0), ci0);
			const float32x4_t agci1 = UniformGf ? vmulq_laneq_f32(ci1, v_ai, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi1 + kk), v_ai, 1), ci1);
			const float32x4_t agci2 = UniformGf ? vmulq_laneq_f32(ci2, v_ai, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi2 + kk), v_ai, 2), ci2);

			if constexpr (FluxComp == 0)
			{
				const float32x4_t fi = vld1q_f32(Fi + kk);
				const float32x4_t fn = vaddq_f32(vmulq_laneq_f32(fi, v_vvi, 0), agci0);
				vst1q_f32(Ip0 + kk, vaddq_f32(vsubq_f32(vmulq_laneq_f32(ip0, v_ui, 0), vmulq_laneq_f32(fi, v_ui, 1)), vmulq_laneq_f32(fn, v_ui, 2)));
				vst1q_f32(Fi + kk, fn);
			}
			else
				vst1q_f32(Ip0 + kk, vaddq_f32(vmulq_laneq_f32(ip0, v_vvi, 0), agci0));

			if constexpr (FluxComp == 1)
			{
				const float32x4_t fi = vld1q_f32(Fi + kk);
				const float32x4_t fn = vaddq_f32(vmulq_laneq_f32(fi, v_vvi, 1), agci1);
				vst1q_f32(Ip1 + kk, vaddq_f32(vsubq_f32(vmulq_laneq_f32(ip1, v_ui, 0), vmulq_laneq_f32(fi, v_ui, 1)), vmulq_laneq_f32(fn, v_ui, 2)));
				vst1q_f32(Fi + kk, fn);
			}
			else
				vst1q_f32(Ip1 + kk, vaddq_f32(vmulq_laneq_f32(ip1, v_vvi, 1), agci1));

			if constexpr (FluxComp == 2)
			{
				const float32x4_t fi = vld1q_f32(Fi + kk);
				const float32x4_t fn = vaddq_f32(vmulq_laneq_f32(fi, v_vvi, 2), agci2);
				vst1q_f32(Ip2 + kk, vaddq_f32(vsubq_f32(vmulq_laneq_f32(ip2, v_ui, 0), vmulq_laneq_f32(fi, v_ui, 1)), vmulq_laneq_f32(fn, v_ui, 2)));
				vst1q_f32(Fi + kk, fn);
			}
			else
				vst1q_f32(Ip2 + kk, vaddq_f32(vmulq_laneq_f32(ip2, v_vvi, 2), agci2));
		};

		for (; k + 8 <= fk1; k += 4)
		{
			const float32x4_t vp0n = vld1q_f32(Vp0 + k + 4);
			const float32x4_t vp1n = vld1q_f32(Vp1 + k + 4);
			step(k, vextq_f32(vp0c, vp0n, 1), vextq_f32(vp1c, vp1n, 1));
			vp0c = vp0n;
			vp1c = vp1n;
		}
		if (k + 4 <= fk1)
		{
			step(k, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			k += 4;
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, I0[k - 1], I1[k - 1]);
}

//! Unified single-field chunked 3-flux UPML kernel (handles all-3-prof UPML_PROFILE and 4+ packed UPML cells)
template <bool IsCurr, int Slab>
static ENGINE_CPU_NOINLINE void UpdateUpmlVec(unsigned int fk0, unsigned int fk1, unsigned int segK0,
                                              const Engine_CPU_Kernel::UpmlChunk* __restrict chunks,
                                              float* __restrict X0, float* __restrict X1, float* __restrict X2,
                                              const float* __restrict Y0, const float* __restrict Y1, const float* __restrict Y2,
                                              ptrdiff_t d0, ptrdiff_t d1,
                                              float* __restrict F0, float* __restrict F1, float* __restrict F2)
{
	const float* __restrict Y0_d1 = Y0 + d1;
	const float* __restrict Y2_d1 = Y2 + d1;
	const float* __restrict Y1_d0 = Y1 + d0;
	const float* __restrict Y2_d0 = Y2 + d0;
	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float y0s, float y1s) ENGINE_CPU_LAMBDA_INLINE {
		const unsigned int off = kk - segK0;
		const Engine_CPU_Kernel::UpmlChunk& ch = chunks[off >> 2];
		const unsigned int lane = off & 3u;
		const float y0c = Y0[kk], y1c = Y1[kk], y2c = Y2[kk];
		const float c0 = ((y2c - Y2_d1[kk]) - y1c) + y1s;
		const float c1 = ((y0c - y0s) - y2c) + Y2_d0[kk];
		const float c2 = ((y1c - Y1_d0[kk]) - y0c) + Y0_d1[kk];
		{
			const float f = F0[kk];
			const float fn = ch.vv[0][lane] * f + ch.ag[0][lane] * c0;
			X0[kk] = ch.uvv[0][lane] * X0[kk] - ch.ufo[0][lane] * f + ch.ufn[0][lane] * fn;
			F0[kk] = fn;
		}
		{
			const float f = F1[kk];
			const float fn = ch.vv[1][lane] * f + ch.ag[1][lane] * c1;
			X1[kk] = ch.uvv[1][lane] * X1[kk] - ch.ufo[1][lane] * f + ch.ufn[1][lane] * fn;
			F1[kk] = fn;
		}
		{
			const float f = F2[kk];
			const float fn = ch.vv[2][lane] * f + ch.ag[2][lane] * c2;
			X2[kk] = ch.uvv[2][lane] * X2[kk] - ch.ufo[2][lane] * f + ch.ufn[2][lane] * fn;
			F2[kk] = fn;
		}
	};
#if defined(OPENEMS_CPU_HAS_NEON)
	if (((k - segK0) & 3u) == 0 && k + 4 <= fk1)
	{
		const Engine_CPU_Kernel::UpmlChunk* ch = chunks + ((k - segK0) >> 2);
		auto body = [&](unsigned int kk, const Engine_CPU_Kernel::UpmlChunk& c,
		                float32x4_t y0c, float32x4_t y1c, float32x4_t y0_s, float32x4_t y1_s) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t y2c = vld1q_f32(Y2 + kk);
			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(y2c, vld1q_f32(Y2_d1 + kk)), y1c), y1_s);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(y0c, y0_s), y2c), vld1q_f32(Y2_d0 + kk));
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(y1c, vld1q_f32(Y1_d0 + kk)), y0c), vld1q_f32(Y0_d1 + kk));
			{
				const float32x4_t f = vld1q_f32(F0 + kk);
				const float32x4_t fn = vaddq_f32((SlabFlux<Slab, 0>::MulVV ? vmulq_f32(vld1q_f32(c.vv[0]), f) : f), vmulq_f32(vld1q_f32(c.ag[0]), c0));
				const float32x4_t xf = vsubq_f32((SlabFlux<Slab, 0>::MulUVV ? vmulq_f32(vld1q_f32(c.uvv[0]), vld1q_f32(X0 + kk)) : vld1q_f32(X0 + kk)), vmulq_f32(vld1q_f32(c.ufo[0]), f));
				vst1q_f32(X0 + kk, vaddq_f32(xf, vmulq_f32(vld1q_f32((SlabFlux<Slab, 0>::OneUF ? c.ufo[0] : c.ufn[0])), fn)));
				vst1q_f32(F0 + kk, fn);
			}
			{
				const float32x4_t f = vld1q_f32(F1 + kk);
				const float32x4_t fn = vaddq_f32((SlabFlux<Slab, 1>::MulVV ? vmulq_f32(vld1q_f32(c.vv[1]), f) : f), vmulq_f32(vld1q_f32(c.ag[1]), c1));
				const float32x4_t xf = vsubq_f32((SlabFlux<Slab, 1>::MulUVV ? vmulq_f32(vld1q_f32(c.uvv[1]), vld1q_f32(X1 + kk)) : vld1q_f32(X1 + kk)), vmulq_f32(vld1q_f32(c.ufo[1]), f));
				vst1q_f32(X1 + kk, vaddq_f32(xf, vmulq_f32(vld1q_f32((SlabFlux<Slab, 1>::OneUF ? c.ufo[1] : c.ufn[1])), fn)));
				vst1q_f32(F1 + kk, fn);
			}
			{
				const float32x4_t f = vld1q_f32(F2 + kk);
				const float32x4_t fn = vaddq_f32((SlabFlux<Slab, 2>::MulVV ? vmulq_f32(vld1q_f32(c.vv[2]), f) : f), vmulq_f32(vld1q_f32(c.ag[2]), c2));
				const float32x4_t xf = vsubq_f32((SlabFlux<Slab, 2>::MulUVV ? vmulq_f32(vld1q_f32(c.uvv[2]), vld1q_f32(X2 + kk)) : vld1q_f32(X2 + kk)), vmulq_f32(vld1q_f32(c.ufo[2]), f));
				vst1q_f32(X2 + kk, vaddq_f32(xf, vmulq_f32(vld1q_f32((SlabFlux<Slab, 2>::OneUF ? c.ufo[2] : c.ufn[2])), fn)));
				vst1q_f32(F2 + kk, fn);
			}
		};
		if constexpr (!IsCurr)
		{
			float32x4_t y0_prev = vdupq_n_f32(Y0[k > 0 ? k - 1 : 0]);
			float32x4_t y1_prev = vdupq_n_f32(Y1[k > 0 ? k - 1 : 0]);
			for (; k + 4 <= fk1; k += 4, ++ch)
			{
				const float32x4_t y0c = vld1q_f32(Y0 + k);
				const float32x4_t y1c = vld1q_f32(Y1 + k);
				const float32x4_t y0_s = vextq_f32(y0_prev, y0c, 3);
				const float32x4_t y1_s = vextq_f32(y1_prev, y1c, 3);
				y0_prev = y0c;
				y1_prev = y1c;
				body(k, *ch, y0c, y1c, y0_s, y1_s);
			}
		}
		else
		{
			float32x4_t y0c = vld1q_f32(Y0 + k);
			float32x4_t y1c = vld1q_f32(Y1 + k);
			for (; k + 8 <= fk1; k += 4, ++ch)
			{
				const float32x4_t y0n = vld1q_f32(Y0 + k + 4);
				const float32x4_t y1n = vld1q_f32(Y1 + k + 4);
				body(k, *ch, y0c, y1c, vextq_f32(y0c, y0n, 1), vextq_f32(y1c, y1n, 1));
				y0c = y0n;
				y1c = y1n;
			}
			if (k + 4 <= fk1)
			{
				body(k, *ch, y0c, y1c, vld1q_f32(Y0 + k + 1), vld1q_f32(Y1 + k + 1));
				k += 4;
			}
		}
	}
#endif
	for (; k < fk1; ++k)
	{
		const float y0s = IsCurr ? Y0[k + 1] : Y0[k > 0 ? k - 1 : 0];
		const float y1s = IsCurr ? Y1[k + 1] : Y1[k > 0 ? k - 1 : 0];
		scalarOne(k, y0s, y1s);
	}
}

//! Fused 6-component V(s, m) + I(s-1, m) chunked UPML kernel (handles paired UPML_PROFILE & UPML4 in registers)
template <int Slab, bool SIsC0>
static ENGINE_CPU_NOINLINE void UpdateVIUpmlVec(unsigned int fk0, unsigned int fk1,
                                                const VILineCtx& ctx,
                                                unsigned int svK0, unsigned int siK0,
                                                const Engine_CPU_Kernel::UpmlChunk* __restrict chunksV,
                                                const Engine_CPU_Kernel::UpmlChunk* __restrict chunksI,
                                                float* __restrict const Fv[3], float* __restrict const Fi[3])
{
	float* __restrict V0 = ctx.V0; float* __restrict V1 = ctx.V1; float* __restrict V2 = ctx.V2;
	const float* __restrict I0 = ctx.I0; const float* __restrict I1 = ctx.I1; const float* __restrict I2 = ctx.I2;
	const float* __restrict Vp0 = ctx.Vp0; const float* __restrict Vp1 = ctx.Vp1; const float* __restrict Vp2 = ctx.Vp2;
	float* __restrict Ip0 = ctx.Ip0; float* __restrict Ip1 = ctx.Ip1; float* __restrict Ip2 = ctx.Ip2;
	const float* __restrict I_mA = ctx.I_mA; const float* __restrict I_mB = ctx.I_mB;
	const float* __restrict Vp_mA = ctx.Vp_mA; const float* __restrict Vp_mB = ctx.Vp_mB;
	float* __restrict Fv0 = Fv[0]; float* __restrict Fv1 = Fv[1]; float* __restrict Fv2 = Fv[2];
	float* __restrict Fi0 = Fi[0]; float* __restrict Fi1 = Fi[1]; float* __restrict Fi2 = Fi[2];

	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float i0s, float i1s) ENGINE_CPU_LAMBDA_INLINE {
		const unsigned int oV = kk - svK0, oI = kk - siK0;
		const Engine_CPU_Kernel::UpmlChunk& cV = chunksV[oV >> 2];
		const Engine_CPU_Kernel::UpmlChunk& cI = chunksI[oI >> 2];
		const unsigned int lV = oV & 3u, lI = oI & 3u;
		const float i0c = I0[kk], i1c = I1[kk], i2c = I2[kk];
		const float ip0 = Ip0[kk], ip1 = Ip1[kk], ip2 = Ip2[kk];
		float cv0, cv1, cv2;
		if constexpr (SIsC0)
		{
			cv0 = ((i2c - I_mA[kk]) - i1c) + i1s;
			cv1 = ((i0c - i0s) - i2c) + ip2;
			cv2 = ((i1c - ip1) - i0c) + I_mB[kk];
		}
		else
		{
			cv0 = ((i2c - ip2) - i1c) + i1s;
			cv1 = ((i0c - i0s) - i2c) + I_mA[kk];
			cv2 = ((i1c - I_mB[kk]) - i0c) + ip0;
		}
		const float fv0 = Fv0[kk], fnv0 = cV.vv[0][lV] * fv0 + cV.ag[0][lV] * cv0;
		const float vn0 = cV.uvv[0][lV] * V0[kk] - cV.ufo[0][lV] * fv0 + cV.ufn[0][lV] * fnv0;
		V0[kk] = vn0; Fv0[kk] = fnv0;
		const float fv1 = Fv1[kk], fnv1 = cV.vv[1][lV] * fv1 + cV.ag[1][lV] * cv1;
		const float vn1 = cV.uvv[1][lV] * V1[kk] - cV.ufo[1][lV] * fv1 + cV.ufn[1][lV] * fnv1;
		V1[kk] = vn1; Fv1[kk] = fnv1;
		const float fv2 = Fv2[kk], fnv2 = cV.vv[2][lV] * fv2 + cV.ag[2][lV] * cv2;
		const float vn2 = cV.uvv[2][lV] * V2[kk] - cV.ufo[2][lV] * fv2 + cV.ufn[2][lV] * fnv2;
		V2[kk] = vn2; Fv2[kk] = fnv2;

		const float vp0 = Vp0[kk], vp1 = Vp1[kk], vp2 = Vp2[kk];
		float ci0, ci1, ci2;
		if constexpr (SIsC0)
		{
			ci0 = ((vp2 - Vp_mA[kk]) - vp1) + Vp1[kk + 1];
			ci1 = ((vp0 - Vp0[kk + 1]) - vp2) + vn2;
			ci2 = ((vp1 - vn1) - vp0) + Vp_mB[kk];
		}
		else
		{
			ci0 = ((vp2 - vn2) - vp1) + Vp1[kk + 1];
			ci1 = ((vp0 - Vp0[kk + 1]) - vp2) + Vp_mA[kk];
			ci2 = ((vp1 - Vp_mB[kk]) - vp0) + vn0;
		}
		const float fi0 = Fi0[kk], fni0 = cI.vv[0][lI] * fi0 + cI.ag[0][lI] * ci0;
		Ip0[kk] = cI.uvv[0][lI] * ip0 - cI.ufo[0][lI] * fi0 + cI.ufn[0][lI] * fni0;
		Fi0[kk] = fni0;
		const float fi1 = Fi1[kk], fni1 = cI.vv[1][lI] * fi1 + cI.ag[1][lI] * ci1;
		Ip1[kk] = cI.uvv[1][lI] * ip1 - cI.ufo[1][lI] * fi1 + cI.ufn[1][lI] * fni1;
		Fi1[kk] = fni1;
		const float fi2 = Fi2[kk], fni2 = cI.vv[2][lI] * fi2 + cI.ag[2][lI] * ci2;
		Ip2[kk] = cI.uvv[2][lI] * ip2 - cI.ufo[2][lI] * fi2 + cI.ufn[2][lI] * fni2;
		Fi2[kk] = fni2;
	};
#if defined(OPENEMS_CPU_HAS_NEON)
	if (((k - svK0) & 3u) == 0 && ((k - siK0) & 3u) == 0 && k + 4 <= fk1)
	{
		const Engine_CPU_Kernel::UpmlChunk* chV = chunksV + ((k - svK0) >> 2);
		const Engine_CPU_Kernel::UpmlChunk* chI = chunksI + ((k - siK0) >> 2);
		float32x4_t i0_prev = vdupq_n_f32(I0[k > 0 ? k - 1 : 0]);
		float32x4_t i1_prev = vdupq_n_f32(I1[k > 0 ? k - 1 : 0]);
		float32x4_t vp0c = vld1q_f32(Vp0 + k);
		float32x4_t vp1c = vld1q_f32(Vp1 + k);

		auto step = [&](auto cells, unsigned int kk, const Engine_CPU_Kernel::UpmlChunk& cV, const Engine_CPU_Kernel::UpmlChunk& cI,
		                float32x4_t vp0_cur, float32x4_t vp1_cur, float32x4_t vp0_zp, float32x4_t vp1_zp) ENGINE_CPU_LAMBDA_INLINE {
			constexpr int N = decltype(cells)::value;
			const float32x4_t i0c = vld1q_f32(I0 + kk);
			const float32x4_t i1c = vld1q_f32(I1 + kk);
			const float32x4_t i2c = vld1q_f32(I2 + kk);
			const float32x4_t i0_zm = vextq_f32(i0_prev, i0c, 3);
			const float32x4_t i1_zm = vextq_f32(i1_prev, i1c, 3);
			i0_prev = i0c;
			i1_prev = i1c;

			const float32x4_t imA = vld1q_f32(I_mA + kk);
			const float32x4_t imB = vld1q_f32(I_mB + kk);
			const float32x4_t ip0 = vld1q_f32(Ip0 + kk);
			const float32x4_t ip1 = vld1q_f32(Ip1 + kk);
			const float32x4_t ip2 = vld1q_f32(Ip2 + kk);

			float32x4_t cv0, cv1, cv2;
			if constexpr (SIsC0)
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, imA), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), ip2);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, ip1), i0c), imB);
			}
			else
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, ip2), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), imA);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, imB), i0c), ip0);
			}

			const float32x4_t fv0 = LoadN<N>(Fv0 + kk);
			const float32x4_t fnv0 = vaddq_f32((SlabFlux<Slab, 0>::MulVV ? vmulq_f32(vld1q_f32(cV.vv[0]), fv0) : fv0), vmulq_f32(vld1q_f32(cV.ag[0]), cv0));
			const float32x4_t vn0 = vaddq_f32(vsubq_f32((SlabFlux<Slab, 0>::MulUVV ? vmulq_f32(vld1q_f32(cV.uvv[0]), vld1q_f32(V0 + kk)) : vld1q_f32(V0 + kk)), vmulq_f32(vld1q_f32(cV.ufo[0]), fv0)), vmulq_f32(vld1q_f32((SlabFlux<Slab, 0>::OneUF ? cV.ufo[0] : cV.ufn[0])), fnv0));
			StoreN<N>(V0 + kk, vn0);
			StoreN<N>(Fv0 + kk, fnv0);

			const float32x4_t fv1 = LoadN<N>(Fv1 + kk);
			const float32x4_t fnv1 = vaddq_f32((SlabFlux<Slab, 1>::MulVV ? vmulq_f32(vld1q_f32(cV.vv[1]), fv1) : fv1), vmulq_f32(vld1q_f32(cV.ag[1]), cv1));
			const float32x4_t vn1 = vaddq_f32(vsubq_f32((SlabFlux<Slab, 1>::MulUVV ? vmulq_f32(vld1q_f32(cV.uvv[1]), vld1q_f32(V1 + kk)) : vld1q_f32(V1 + kk)), vmulq_f32(vld1q_f32(cV.ufo[1]), fv1)), vmulq_f32(vld1q_f32((SlabFlux<Slab, 1>::OneUF ? cV.ufo[1] : cV.ufn[1])), fnv1));
			StoreN<N>(V1 + kk, vn1);
			StoreN<N>(Fv1 + kk, fnv1);

			const float32x4_t fv2 = LoadN<N>(Fv2 + kk);
			const float32x4_t fnv2 = vaddq_f32((SlabFlux<Slab, 2>::MulVV ? vmulq_f32(vld1q_f32(cV.vv[2]), fv2) : fv2), vmulq_f32(vld1q_f32(cV.ag[2]), cv2));
			const float32x4_t vn2 = vaddq_f32(vsubq_f32((SlabFlux<Slab, 2>::MulUVV ? vmulq_f32(vld1q_f32(cV.uvv[2]), vld1q_f32(V2 + kk)) : vld1q_f32(V2 + kk)), vmulq_f32(vld1q_f32(cV.ufo[2]), fv2)), vmulq_f32(vld1q_f32((SlabFlux<Slab, 2>::OneUF ? cV.ufo[2] : cV.ufn[2])), fnv2));
			StoreN<N>(V2 + kk, vn2);
			StoreN<N>(Fv2 + kk, fnv2);

			const float32x4_t vp2c = vld1q_f32(Vp2 + kk);
			const float32x4_t vpmA = vld1q_f32(Vp_mA + kk);
			const float32x4_t vpmB = vld1q_f32(Vp_mB + kk);

			float32x4_t ci0, ci1, ci2;
			if constexpr (SIsC0)
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vpmA), vp1_cur), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vn2);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vn1), vp0_cur), vpmB);
			}
			else
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vn2), vp1_cur), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vpmA);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vpmB), vp0_cur), vn0);
			}

			const float32x4_t fi0 = LoadN<N>(Fi0 + kk);
			const float32x4_t fni0 = vaddq_f32((SlabFlux<Slab, 0>::MulVV ? vmulq_f32(vld1q_f32(cI.vv[0]), fi0) : fi0), vmulq_f32(vld1q_f32(cI.ag[0]), ci0));
			StoreN<N>(Ip0 + kk, vaddq_f32(vsubq_f32((SlabFlux<Slab, 0>::MulUVV ? vmulq_f32(vld1q_f32(cI.uvv[0]), ip0) : ip0), vmulq_f32(vld1q_f32(cI.ufo[0]), fi0)), vmulq_f32(vld1q_f32((SlabFlux<Slab, 0>::OneUF ? cI.ufo[0] : cI.ufn[0])), fni0)));
			StoreN<N>(Fi0 + kk, fni0);

			const float32x4_t fi1 = LoadN<N>(Fi1 + kk);
			const float32x4_t fni1 = vaddq_f32((SlabFlux<Slab, 1>::MulVV ? vmulq_f32(vld1q_f32(cI.vv[1]), fi1) : fi1), vmulq_f32(vld1q_f32(cI.ag[1]), ci1));
			StoreN<N>(Ip1 + kk, vaddq_f32(vsubq_f32((SlabFlux<Slab, 1>::MulUVV ? vmulq_f32(vld1q_f32(cI.uvv[1]), ip1) : ip1), vmulq_f32(vld1q_f32(cI.ufo[1]), fi1)), vmulq_f32(vld1q_f32((SlabFlux<Slab, 1>::OneUF ? cI.ufo[1] : cI.ufn[1])), fni1)));
			StoreN<N>(Fi1 + kk, fni1);

			const float32x4_t fi2 = LoadN<N>(Fi2 + kk);
			const float32x4_t fni2 = vaddq_f32((SlabFlux<Slab, 2>::MulVV ? vmulq_f32(vld1q_f32(cI.vv[2]), fi2) : fi2), vmulq_f32(vld1q_f32(cI.ag[2]), ci2));
			StoreN<N>(Ip2 + kk, vaddq_f32(vsubq_f32((SlabFlux<Slab, 2>::MulUVV ? vmulq_f32(vld1q_f32(cI.uvv[2]), ip2) : ip2), vmulq_f32(vld1q_f32(cI.ufo[2]), fi2)), vmulq_f32(vld1q_f32((SlabFlux<Slab, 2>::OneUF ? cI.ufo[2] : cI.ufn[2])), fni2)));
			StoreN<N>(Fi2 + kk, fni2);
		};

		for (; k + 8 <= fk1; k += 4, ++chV, ++chI)
		{
			const float32x4_t vp0n = vld1q_f32(Vp0 + k + 4);
			const float32x4_t vp1n = vld1q_f32(Vp1 + k + 4);
			step(std::integral_constant<int, 4>(), k, *chV, *chI, vp0c, vp1c, vextq_f32(vp0c, vp0n, 1), vextq_f32(vp1c, vp1n, 1));
			vp0c = vp0n;
			vp1c = vp1n;
		}
		if (k + 4 <= fk1)
		{
			step(std::integral_constant<int, 4>(), k, *chV, *chI, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			k += 4;
			++chV;
			++chI;
		}
		// the last 1 to 3 cells, if the vector and its upper neighbours are within the line (a chunk has all four lanes)
		if (k < fk1 && k + 5 <= ctx.nF)
		{
			vp0c = vld1q_f32(Vp0 + k);
			vp1c = vld1q_f32(Vp1 + k);
			const float32x4_t vp0_zp = vld1q_f32(Vp0 + k + 1), vp1_zp = vld1q_f32(Vp1 + k + 1);
			switch (fk1 - k)
			{
			case 1: step(std::integral_constant<int, 1>(), k, *chV, *chI, vp0c, vp1c, vp0_zp, vp1_zp); break;
			case 2: step(std::integral_constant<int, 2>(), k, *chV, *chI, vp0c, vp1c, vp0_zp, vp1_zp); break;
			default: step(std::integral_constant<int, 3>(), k, *chV, *chI, vp0c, vp1c, vp0_zp, vp1_zp); break;
			}
			k = fk1;
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, I0[k > 0 ? k - 1 : 0], I1[k > 0 ? k - 1 : 0]);
}

// ============================================================================
// Specialized 1-axis UPML kernels (comp L is lossy with NO flux, C1=(L+1)%3
// has vv==1 && uvv==1, C2=(L+2)%3 has vv==1 && ufo==ufn). Bit-exact FP32!
// ============================================================================

template <bool IsCurr, int L, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateUpml1Axis(unsigned int fk0, unsigned int fk1,
                                                float* __restrict X0, float* __restrict X1, float* __restrict X2,
                                                const float* __restrict Y0, const float* __restrict Y1, const float* __restrict Y2,
                                                ptrdiff_t d0, ptrdiff_t d1,
                                                const Engine_CPU_Kernel::FastSeg& seg, const Engine_CPU_Kernel::FastUpml& up,
                                                float* __restrict F1, float* __restrict F2,
                                                const float* __restrict gf0, const float* __restrict gf1, const float* __restrict gf2)
{
	constexpr int C1 = (L + 1) % 3;
	constexpr int C2 = (L + 2) % 3;
	const float* __restrict Y0_d1 = Y0 + d1;
	const float* __restrict Y2_d1 = Y2 + d1;
	const float* __restrict Y1_d0 = Y1 + d0;
	const float* __restrict Y2_d0 = Y2 + d0;
	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float y0s, float y1s) ENGINE_CPU_LAMBDA_INLINE {
		const float y0c = Y0[kk], y1c = Y1[kk], y2c = Y2[kk];
		const float c[3] = {
			((y2c - Y2_d1[kk]) - y1c) + y1s,
			((y0c - y0s) - y2c) + Y2_d0[kk],
			((y1c - Y1_d0[kk]) - y0c) + Y0_d1[kk]
		};
		const float ag[3] = {
			UniformGf ? seg.a[0] : (seg.a[0] * gf0[kk]),
			UniformGf ? seg.a[1] : (seg.a[1] * gf1[kk]),
			UniformGf ? seg.a[2] : (seg.a[2] * gf2[kk])
		};
		float* X[3] = {X0, X1, X2};
		X[L][kk] = seg.vv[L] * X[L][kk] + ag[L] * c[L];
		{
			const float f = F1[kk];
			const float fn = f + ag[C1] * c[C1];
			X[C1][kk] = (X[C1][kk] - up.ufo[C1] * f) + up.ufn[C1] * fn;
			F1[kk] = fn;
		}
		{
			const float f = F2[kk];
			const float fn = f + ag[C2] * c[C2];
			X[C2][kk] = (up.uvv[C2] * X[C2][kk] - up.ufo[C2] * f) + up.ufo[C2] * fn;
			F2[kk] = fn;
		}
	};
	if constexpr (!IsCurr)
	{
		if (k == 0 && k < fk1 && !FirstInVector(fk1))
		{
			scalarOne(0, Y0[0], Y1[0]);
			k = 1;
		}
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		const float32x4_t v_a = {seg.a[0], seg.a[1], seg.a[2], up.ufo[C2]};
		const float32x4_t v_c = {seg.vv[L], up.ufo[C1], up.ufn[C1], up.uvv[C2]};
		auto body = [&](unsigned int kk, float32x4_t y0c, float32x4_t y1c, float32x4_t y0_s, float32x4_t y1_s) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t y2c = vld1q_f32(Y2 + kk);
			const float32x4_t c0 = vaddq_f32(vsubq_f32(vsubq_f32(y2c, vld1q_f32(Y2_d1 + kk)), y1c), y1_s);
			const float32x4_t c1 = vaddq_f32(vsubq_f32(vsubq_f32(y0c, y0_s), y2c), vld1q_f32(Y2_d0 + kk));
			const float32x4_t c2 = vaddq_f32(vsubq_f32(vsubq_f32(y1c, vld1q_f32(Y1_d0 + kk)), y0c), vld1q_f32(Y0_d1 + kk));
			const float32x4_t agc[3] = {
				UniformGf ? vmulq_laneq_f32(c0, v_a, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gf0 + kk), v_a, 0), c0),
				UniformGf ? vmulq_laneq_f32(c1, v_a, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gf1 + kk), v_a, 1), c1),
				UniformGf ? vmulq_laneq_f32(c2, v_a, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gf2 + kk), v_a, 2), c2)
			};
			float* X[3] = {X0, X1, X2};
			vst1q_f32(X[L] + kk, vaddq_f32(vmulq_laneq_f32(vld1q_f32(X[L] + kk), v_c, 0), agc[L]));
			{
				const float32x4_t f = vld1q_f32(F1 + kk);
				const float32x4_t fn = vaddq_f32(f, agc[C1]);
				vst1q_f32(X[C1] + kk, vaddq_f32(vsubq_f32(vld1q_f32(X[C1] + kk), vmulq_laneq_f32(f, v_c, 1)), vmulq_laneq_f32(fn, v_c, 2)));
				vst1q_f32(F1 + kk, fn);
			}
			{
				const float32x4_t f = vld1q_f32(F2 + kk);
				const float32x4_t fn = vaddq_f32(f, agc[C2]);
				vst1q_f32(X[C2] + kk, vaddq_f32(vsubq_f32(vmulq_laneq_f32(vld1q_f32(X[C2] + kk), v_c, 3), vmulq_laneq_f32(f, v_a, 3)), vmulq_laneq_f32(fn, v_a, 3)));
				vst1q_f32(F2 + kk, fn);
			}
		};
		if constexpr (!IsCurr)
		{
			float32x4_t y0_prev = vdupq_n_f32(Y0[k > 0 ? k - 1 : 0]);
			float32x4_t y1_prev = vdupq_n_f32(Y1[k > 0 ? k - 1 : 0]);
			for (; k + 4 <= fk1; k += 4)
			{
				const float32x4_t y0c = vld1q_f32(Y0 + k);
				const float32x4_t y1c = vld1q_f32(Y1 + k);
				const float32x4_t y0_s = vextq_f32(y0_prev, y0c, 3);
				const float32x4_t y1_s = vextq_f32(y1_prev, y1c, 3);
				y0_prev = y0c;
				y1_prev = y1c;
				body(k, y0c, y1c, y0_s, y1_s);
			}
		}
		else
		{
			float32x4_t y0c = vld1q_f32(Y0 + k);
			float32x4_t y1c = vld1q_f32(Y1 + k);
			for (; k + 8 <= fk1; k += 4)
			{
				const float32x4_t y0n = vld1q_f32(Y0 + k + 4);
				const float32x4_t y1n = vld1q_f32(Y1 + k + 4);
				body(k, y0c, y1c, vextq_f32(y0c, y0n, 1), vextq_f32(y1c, y1n, 1));
				y0c = y0n;
				y1c = y1n;
			}
			if (k + 4 <= fk1)
			{
				body(k, y0c, y1c, vld1q_f32(Y0 + k + 1), vld1q_f32(Y1 + k + 1));
				k += 4;
			}
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, IsCurr ? Y0[k + 1] : Y0[k - 1], IsCurr ? Y1[k + 1] : Y1[k - 1]);
}

//! Fused 6-component V(s, m) + I(s-1, m) kernel for 1-axis UPML slabs (4 fluxes total, 4 NEON coeff regs, zero spills)
template <int L, bool SIsC0, bool UniformGf>
static ENGINE_CPU_NOINLINE void UpdateVIUpml1Axis(unsigned int fk0, unsigned int fk1,
                                                  const VILineCtx& ctx,
                                                  const Engine_CPU_Kernel::FastSeg& sv, const Engine_CPU_Kernel::FastSeg& si,
                                                  const Engine_CPU_Kernel::FastUpml& upv, const Engine_CPU_Kernel::FastUpml& upi,
                                                  float* __restrict Fv1, float* __restrict Fv2,
                                                  float* __restrict Fi1, float* __restrict Fi2)
{
	constexpr int C1 = (L + 1) % 3;
	constexpr int C2 = (L + 2) % 3;
	float* __restrict V0 = ctx.V0; float* __restrict V1 = ctx.V1; float* __restrict V2 = ctx.V2;
	const float* __restrict I0 = ctx.I0; const float* __restrict I1 = ctx.I1; const float* __restrict I2 = ctx.I2;
	const float* __restrict Vp0 = ctx.Vp0; const float* __restrict Vp1 = ctx.Vp1; const float* __restrict Vp2 = ctx.Vp2;
	float* __restrict Ip0 = ctx.Ip0; float* __restrict Ip1 = ctx.Ip1; float* __restrict Ip2 = ctx.Ip2;
	const float* __restrict I_mA = ctx.I_mA; const float* __restrict I_mB = ctx.I_mB;
	const float* __restrict Vp_mA = ctx.Vp_mA; const float* __restrict Vp_mB = ctx.Vp_mB;
	const float* __restrict gfv0 = ctx.gfv0; const float* __restrict gfv1 = ctx.gfv1; const float* __restrict gfv2 = ctx.gfv2;
	const float* __restrict gfi0 = ctx.gfi0; const float* __restrict gfi1 = ctx.gfi1; const float* __restrict gfi2 = ctx.gfi2;

	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float i0s, float i1s) ENGINE_CPU_LAMBDA_INLINE {
		const float i0c = I0[kk], i1c = I1[kk], i2c = I2[kk];
		const float ip[3] = {Ip0[kk], Ip1[kk], Ip2[kk]};
		float cv[3];
		if constexpr (SIsC0)
		{
			cv[0] = ((i2c - I_mA[kk]) - i1c) + i1s;
			cv[1] = ((i0c - i0s) - i2c) + ip[2];
			cv[2] = ((i1c - ip[1]) - i0c) + I_mB[kk];
		}
		else
		{
			cv[0] = ((i2c - ip[2]) - i1c) + i1s;
			cv[1] = ((i0c - i0s) - i2c) + I_mA[kk];
			cv[2] = ((i1c - I_mB[kk]) - i0c) + ip[0];
		}
		const float agv[3] = {
			UniformGf ? sv.a[0] : (sv.a[0] * gfv0[kk]),
			UniformGf ? sv.a[1] : (sv.a[1] * gfv1[kk]),
			UniformGf ? sv.a[2] : (sv.a[2] * gfv2[kk])
		};
		float* V[3] = {V0, V1, V2};
		float vn[3];
		vn[L] = sv.vv[L] * V[L][kk] + agv[L] * cv[L];
		V[L][kk] = vn[L];
		{
			const float f = Fv1[kk];
			const float fn = f + agv[C1] * cv[C1];
			vn[C1] = (V[C1][kk] - upv.ufo[C1] * f) + upv.ufn[C1] * fn;
			V[C1][kk] = vn[C1]; Fv1[kk] = fn;
		}
		{
			const float f = Fv2[kk];
			const float fn = f + agv[C2] * cv[C2];
			vn[C2] = (upv.uvv[C2] * V[C2][kk] - upv.ufo[C2] * f) + upv.ufo[C2] * fn;
			V[C2][kk] = vn[C2]; Fv2[kk] = fn;
		}

		const float vp0 = Vp0[kk], vp1 = Vp1[kk], vp2 = Vp2[kk];
		float ci[3];
		if constexpr (SIsC0)
		{
			ci[0] = ((vp2 - Vp_mA[kk]) - vp1) + Vp1[kk + 1];
			ci[1] = ((vp0 - Vp0[kk + 1]) - vp2) + vn[2];
			ci[2] = ((vp1 - vn[1]) - vp0) + Vp_mB[kk];
		}
		else
		{
			ci[0] = ((vp2 - vn[2]) - vp1) + Vp1[kk + 1];
			ci[1] = ((vp0 - Vp0[kk + 1]) - vp2) + Vp_mA[kk];
			ci[2] = ((vp1 - Vp_mB[kk]) - vp0) + vn[0];
		}
		const float agi[3] = {
			UniformGf ? si.a[0] : (si.a[0] * gfi0[kk]),
			UniformGf ? si.a[1] : (si.a[1] * gfi1[kk]),
			UniformGf ? si.a[2] : (si.a[2] * gfi2[kk])
		};
		float* Ip[3] = {Ip0, Ip1, Ip2};
		Ip[L][kk] = si.vv[L] * ip[L] + agi[L] * ci[L];
		{
			const float f = Fi1[kk];
			const float fn = f + agi[C1] * ci[C1];
			Ip[C1][kk] = (ip[C1] - upi.ufo[C1] * f) + upi.ufn[C1] * fn;
			Fi1[kk] = fn;
		}
		{
			const float f = Fi2[kk];
			const float fn = f + agi[C2] * ci[C2];
			Ip[C2][kk] = (upi.uvv[C2] * ip[C2] - upi.ufo[C2] * f) + upi.ufo[C2] * fn;
			Fi2[kk] = fn;
		}
	};
	if (k == 0 && k < fk1 && !FirstInVector(fk1))
	{
		scalarOne(0, I0[0], I1[0]);
		k = 1;
	}
#if defined(OPENEMS_CPU_HAS_NEON)
	if (k + 4 <= fk1)
	{
		// All 16 constants for V + I packed into just 4 NEON registers!
		const float32x4_t v_av = {sv.a[0], sv.a[1], sv.a[2], upv.ufo[C2]};
		const float32x4_t v_cv = {sv.vv[L], upv.ufo[C1], upv.ufn[C1], upv.uvv[C2]};
		const float32x4_t v_ai = {si.a[0], si.a[1], si.a[2], upi.ufo[C2]};
		const float32x4_t v_ci = {si.vv[L], upi.ufo[C1], upi.ufn[C1], upi.uvv[C2]};

		float32x4_t i0_prev = vdupq_n_f32(I0[k > 0 ? k - 1 : 0]);
		float32x4_t i1_prev = vdupq_n_f32(I1[k > 0 ? k - 1 : 0]);
		float32x4_t vp0c = vld1q_f32(Vp0 + k);
		float32x4_t vp1c = vld1q_f32(Vp1 + k);

		auto step = [&](unsigned int kk, float32x4_t vp0_cur, float32x4_t vp1_cur, float32x4_t vp0_zp, float32x4_t vp1_zp) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t i0c = vld1q_f32(I0 + kk);
			const float32x4_t i1c = vld1q_f32(I1 + kk);
			const float32x4_t i2c = vld1q_f32(I2 + kk);
			const float32x4_t i0_zm = vextq_f32(i0_prev, i0c, 3);
			const float32x4_t i1_zm = vextq_f32(i1_prev, i1c, 3);
			i0_prev = i0c;
			i1_prev = i1c;

			const float32x4_t imA = vld1q_f32(I_mA + kk);
			const float32x4_t imB = vld1q_f32(I_mB + kk);
			const float32x4_t ip[3] = {vld1q_f32(Ip0 + kk), vld1q_f32(Ip1 + kk), vld1q_f32(Ip2 + kk)};

			float32x4_t cv0, cv1, cv2;
			if constexpr (SIsC0)
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, imA), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), ip[2]);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, ip[1]), i0c), imB);
			}
			else
			{
				cv0 = vaddq_f32(vsubq_f32(vsubq_f32(i2c, ip[2]), i1c), i1_zm);
				cv1 = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), imA);
				cv2 = vaddq_f32(vsubq_f32(vsubq_f32(i1c, imB), i0c), ip[0]);
			}
			const float32x4_t agcv[3] = {
				UniformGf ? vmulq_laneq_f32(cv0, v_av, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv0 + kk), v_av, 0), cv0),
				UniformGf ? vmulq_laneq_f32(cv1, v_av, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv1 + kk), v_av, 1), cv1),
				UniformGf ? vmulq_laneq_f32(cv2, v_av, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfv2 + kk), v_av, 2), cv2)
			};

			float* V[3] = {V0, V1, V2};
			float32x4_t vn[3];
			vn[L] = vaddq_f32(vmulq_laneq_f32(vld1q_f32(V[L] + kk), v_cv, 0), agcv[L]);
			vst1q_f32(V[L] + kk, vn[L]);
			{
				const float32x4_t f = vld1q_f32(Fv1 + kk);
				const float32x4_t fn = vaddq_f32(f, agcv[C1]);
				vn[C1] = vaddq_f32(vsubq_f32(vld1q_f32(V[C1] + kk), vmulq_laneq_f32(f, v_cv, 1)), vmulq_laneq_f32(fn, v_cv, 2));
				vst1q_f32(V[C1] + kk, vn[C1]);
				vst1q_f32(Fv1 + kk, fn);
			}
			{
				const float32x4_t f = vld1q_f32(Fv2 + kk);
				const float32x4_t fn = vaddq_f32(f, agcv[C2]);
				vn[C2] = vaddq_f32(vsubq_f32(vmulq_laneq_f32(vld1q_f32(V[C2] + kk), v_cv, 3), vmulq_laneq_f32(f, v_av, 3)), vmulq_laneq_f32(fn, v_av, 3));
				vst1q_f32(V[C2] + kk, vn[C2]);
				vst1q_f32(Fv2 + kk, fn);
			}

			const float32x4_t vp2c = vld1q_f32(Vp2 + kk);
			const float32x4_t vpmA = vld1q_f32(Vp_mA + kk);
			const float32x4_t vpmB = vld1q_f32(Vp_mB + kk);

			float32x4_t ci0, ci1, ci2;
			if constexpr (SIsC0)
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vpmA), vp1_cur), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vn[2]);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vn[1]), vp0_cur), vpmB);
			}
			else
			{
				ci0 = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vn[2]), vp1_cur), vp1_zp);
				ci1 = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vpmA);
				ci2 = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vpmB), vp0_cur), vn[0]);
			}
			const float32x4_t agci[3] = {
				UniformGf ? vmulq_laneq_f32(ci0, v_ai, 0) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi0 + kk), v_ai, 0), ci0),
				UniformGf ? vmulq_laneq_f32(ci1, v_ai, 1) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi1 + kk), v_ai, 1), ci1),
				UniformGf ? vmulq_laneq_f32(ci2, v_ai, 2) : vmulq_f32(vmulq_laneq_f32(vld1q_f32(gfi2 + kk), v_ai, 2), ci2)
			};

			float* Ip[3] = {Ip0, Ip1, Ip2};
			vst1q_f32(Ip[L] + kk, vaddq_f32(vmulq_laneq_f32(ip[L], v_ci, 0), agci[L]));
			{
				const float32x4_t f = vld1q_f32(Fi1 + kk);
				const float32x4_t fn = vaddq_f32(f, agci[C1]);
				vst1q_f32(Ip[C1] + kk, vaddq_f32(vsubq_f32(ip[C1], vmulq_laneq_f32(f, v_ci, 1)), vmulq_laneq_f32(fn, v_ci, 2)));
				vst1q_f32(Fi1 + kk, fn);
			}
			{
				const float32x4_t f = vld1q_f32(Fi2 + kk);
				const float32x4_t fn = vaddq_f32(f, agci[C2]);
				vst1q_f32(Ip[C2] + kk, vaddq_f32(vsubq_f32(vmulq_laneq_f32(ip[C2], v_ci, 3), vmulq_laneq_f32(f, v_ai, 3)), vmulq_laneq_f32(fn, v_ai, 3)));
				vst1q_f32(Fi2 + kk, fn);
			}
		};

		for (; k + 12 <= fk1; k += 8)
		{
			const float32x4_t vp0m = vld1q_f32(Vp0 + k + 4);
			const float32x4_t vp1m = vld1q_f32(Vp1 + k + 4);
			step(k, vp0c, vp1c, vextq_f32(vp0c, vp0m, 1), vextq_f32(vp1c, vp1m, 1));
			const float32x4_t vp0n = vld1q_f32(Vp0 + k + 8);
			const float32x4_t vp1n = vld1q_f32(Vp1 + k + 8);
			step(k + 4, vp0m, vp1m, vextq_f32(vp0m, vp0n, 1), vextq_f32(vp1m, vp1n, 1));
			vp0c = vp0n;
			vp1c = vp1n;
		}
		for (; k + 8 <= fk1; k += 4)
		{
			const float32x4_t vp0n = vld1q_f32(Vp0 + k + 4);
			const float32x4_t vp1n = vld1q_f32(Vp1 + k + 4);
			step(k, vp0c, vp1c, vextq_f32(vp0c, vp0n, 1), vextq_f32(vp1c, vp1n, 1));
			vp0c = vp0n;
			vp1c = vp1n;
		}
		if (k + 4 <= fk1)
		{
			step(k, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			k += 4;
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, I0[k - 1], I1[k - 1]);
}

//! Compact 1-axis single-field chunked UPML_VEC kernel (128-byte chunks, 2 fluxes)
template <bool IsCurr, int L>
static ENGINE_CPU_NOINLINE void UpdateUpmlVec1Axis(unsigned int fk0, unsigned int fk1, unsigned int segK0,
                                                   const Engine_CPU_Kernel::Upml1AxisChunk* __restrict chunks,
                                                   float* __restrict X0, float* __restrict X1, float* __restrict X2,
                                                   const float* __restrict Y0, const float* __restrict Y1, const float* __restrict Y2,
                                                   ptrdiff_t d0, ptrdiff_t d1,
                                                   float* __restrict F1, float* __restrict F2)
{
	constexpr int C1 = (L + 1) % 3;
	constexpr int C2 = (L + 2) % 3;
	const float* __restrict Y0_d1 = Y0 + d1;
	const float* __restrict Y2_d1 = Y2 + d1;
	const float* __restrict Y1_d0 = Y1 + d0;
	const float* __restrict Y2_d0 = Y2 + d0;
	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float y0s, float y1s) ENGINE_CPU_LAMBDA_INLINE {
		const unsigned int off = kk - segK0;
		const Engine_CPU_Kernel::Upml1AxisChunk& ch = chunks[off >> 2];
		const unsigned int lane = off & 3u;
		const float y0c = Y0[kk], y1c = Y1[kk], y2c = Y2[kk];
		const float c[3] = {
			((y2c - Y2_d1[kk]) - y1c) + y1s,
			((y0c - y0s) - y2c) + Y2_d0[kk],
			((y1c - Y1_d0[kk]) - y0c) + Y0_d1[kk]
		};
		float* X[3] = {X0, X1, X2};
		X[L][kk] = ch.vvL[lane] * X[L][kk] + ch.agL[lane] * c[L];
		{
			const float f = F1[kk];
			const float fn = f + ch.ag1[lane] * c[C1];
			X[C1][kk] = (X[C1][kk] - ch.ufo1[lane] * f) + ch.ufn1[lane] * fn;
			F1[kk] = fn;
		}
		{
			const float f = F2[kk];
			const float fn = f + ch.ag2[lane] * c[C2];
			const float ufo = ch.ufo2[lane];
			X[C2][kk] = (ch.uvv2[lane] * X[C2][kk] - ufo * f) + ufo * fn;
			F2[kk] = fn;
		}
	};
#if defined(OPENEMS_CPU_HAS_NEON)
	if (((k - segK0) & 3u) == 0 && k + 4 <= fk1)
	{
		const Engine_CPU_Kernel::Upml1AxisChunk* ch = chunks + ((k - segK0) >> 2);
		auto body = [&](unsigned int kk, const Engine_CPU_Kernel::Upml1AxisChunk& c,
		                float32x4_t y0c, float32x4_t y1c, float32x4_t y0_s, float32x4_t y1_s) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t y2c = vld1q_f32(Y2 + kk);
			const float32x4_t cv[3] = {
				vaddq_f32(vsubq_f32(vsubq_f32(y2c, vld1q_f32(Y2_d1 + kk)), y1c), y1_s),
				vaddq_f32(vsubq_f32(vsubq_f32(y0c, y0_s), y2c), vld1q_f32(Y2_d0 + kk)),
				vaddq_f32(vsubq_f32(vsubq_f32(y1c, vld1q_f32(Y1_d0 + kk)), y0c), vld1q_f32(Y0_d1 + kk))
			};
			float* X[3] = {X0, X1, X2};
			vst1q_f32(X[L] + kk, vaddq_f32(vmulq_f32(vld1q_f32(c.vvL), vld1q_f32(X[L] + kk)), vmulq_f32(vld1q_f32(c.agL), cv[L])));
			{
				const float32x4_t f = vld1q_f32(F1 + kk);
				const float32x4_t fn = vaddq_f32(f, vmulq_f32(vld1q_f32(c.ag1), cv[C1]));
				vst1q_f32(X[C1] + kk, vaddq_f32(vsubq_f32(vld1q_f32(X[C1] + kk), vmulq_f32(vld1q_f32(c.ufo1), f)), vmulq_f32(vld1q_f32(c.ufn1), fn)));
				vst1q_f32(F1 + kk, fn);
			}
			{
				const float32x4_t f = vld1q_f32(F2 + kk);
				const float32x4_t fn = vaddq_f32(f, vmulq_f32(vld1q_f32(c.ag2), cv[C2]));
				const float32x4_t ufo = vld1q_f32(c.ufo2);
				vst1q_f32(X[C2] + kk, vaddq_f32(vsubq_f32(vmulq_f32(vld1q_f32(c.uvv2), vld1q_f32(X[C2] + kk)), vmulq_f32(ufo, f)), vmulq_f32(ufo, fn)));
				vst1q_f32(F2 + kk, fn);
			}
		};
		if constexpr (!IsCurr)
		{
			float32x4_t y0_prev = vdupq_n_f32(Y0[k > 0 ? k - 1 : 0]);
			float32x4_t y1_prev = vdupq_n_f32(Y1[k > 0 ? k - 1 : 0]);
			for (; k + 4 <= fk1; k += 4, ++ch)
			{
				const float32x4_t y0c = vld1q_f32(Y0 + k);
				const float32x4_t y1c = vld1q_f32(Y1 + k);
				const float32x4_t y0_s = vextq_f32(y0_prev, y0c, 3);
				const float32x4_t y1_s = vextq_f32(y1_prev, y1c, 3);
				y0_prev = y0c;
				y1_prev = y1c;
				body(k, *ch, y0c, y1c, y0_s, y1_s);
			}
		}
		else
		{
			float32x4_t y0c = vld1q_f32(Y0 + k);
			float32x4_t y1c = vld1q_f32(Y1 + k);
			for (; k + 8 <= fk1; k += 4, ++ch)
			{
				const float32x4_t y0n = vld1q_f32(Y0 + k + 4);
				const float32x4_t y1n = vld1q_f32(Y1 + k + 4);
				body(k, *ch, y0c, y1c, vextq_f32(y0c, y0n, 1), vextq_f32(y1c, y1n, 1));
				y0c = y0n;
				y1c = y1n;
			}
			if (k + 4 <= fk1)
			{
				body(k, *ch, y0c, y1c, vld1q_f32(Y0 + k + 1), vld1q_f32(Y1 + k + 1));
				k += 4;
			}
		}
	}
#endif
	for (; k < fk1; ++k)
	{
		const float y0s = IsCurr ? Y0[k + 1] : Y0[k > 0 ? k - 1 : 0];
		const float y1s = IsCurr ? Y1[k + 1] : Y1[k > 0 ? k - 1 : 0];
		scalarOne(k, y0s, y1s);
	}
}

//! Fused 6-component V(s, m) + I(s-1, m) 1-axis chunked UPML_VEC kernel (128-byte chunks, 4 fluxes total)
template <int L, bool SIsC0>
static ENGINE_CPU_NOINLINE void UpdateVIUpmlVec1Axis(unsigned int fk0, unsigned int fk1,
                                                     const VILineCtx& ctx,
                                                     unsigned int svK0, unsigned int siK0,
                                                     const Engine_CPU_Kernel::Upml1AxisChunk* __restrict chunksV,
                                                     const Engine_CPU_Kernel::Upml1AxisChunk* __restrict chunksI,
                                                     float* __restrict Fv1, float* __restrict Fv2,
                                                     float* __restrict Fi1, float* __restrict Fi2)
{
	constexpr int C1 = (L + 1) % 3;
	constexpr int C2 = (L + 2) % 3;
	float* __restrict V0 = ctx.V0; float* __restrict V1 = ctx.V1; float* __restrict V2 = ctx.V2;
	const float* __restrict I0 = ctx.I0; const float* __restrict I1 = ctx.I1; const float* __restrict I2 = ctx.I2;
	const float* __restrict Vp0 = ctx.Vp0; const float* __restrict Vp1 = ctx.Vp1; const float* __restrict Vp2 = ctx.Vp2;
	float* __restrict Ip0 = ctx.Ip0; float* __restrict Ip1 = ctx.Ip1; float* __restrict Ip2 = ctx.Ip2;
	const float* __restrict I_mA = ctx.I_mA; const float* __restrict I_mB = ctx.I_mB;
	const float* __restrict Vp_mA = ctx.Vp_mA; const float* __restrict Vp_mB = ctx.Vp_mB;

	unsigned int k = fk0;
	auto scalarOne = [&](unsigned int kk, float i0s, float i1s) ENGINE_CPU_LAMBDA_INLINE {
		const unsigned int oV = kk - svK0, oI = kk - siK0;
		const Engine_CPU_Kernel::Upml1AxisChunk& cV = chunksV[oV >> 2];
		const Engine_CPU_Kernel::Upml1AxisChunk& cI = chunksI[oI >> 2];
		const unsigned int lV = oV & 3u, lI = oI & 3u;
		const float i0c = I0[kk], i1c = I1[kk], i2c = I2[kk];
		const float ip[3] = {Ip0[kk], Ip1[kk], Ip2[kk]};
		float cv[3];
		if constexpr (SIsC0)
		{
			cv[0] = ((i2c - I_mA[kk]) - i1c) + i1s;
			cv[1] = ((i0c - i0s) - i2c) + ip[2];
			cv[2] = ((i1c - ip[1]) - i0c) + I_mB[kk];
		}
		else
		{
			cv[0] = ((i2c - ip[2]) - i1c) + i1s;
			cv[1] = ((i0c - i0s) - i2c) + I_mA[kk];
			cv[2] = ((i1c - I_mB[kk]) - i0c) + ip[0];
		}
		float* V[3] = {V0, V1, V2};
		float vn[3];
		vn[L] = cV.vvL[lV] * V[L][kk] + cV.agL[lV] * cv[L];
		V[L][kk] = vn[L];
		{
			const float f = Fv1[kk];
			const float fn = f + cV.ag1[lV] * cv[C1];
			vn[C1] = (V[C1][kk] - cV.ufo1[lV] * f) + cV.ufn1[lV] * fn;
			V[C1][kk] = vn[C1]; Fv1[kk] = fn;
		}
		{
			const float f = Fv2[kk];
			const float fn = f + cV.ag2[lV] * cv[C2];
			const float ufo = cV.ufo2[lV];
			vn[C2] = (cV.uvv2[lV] * V[C2][kk] - ufo * f) + ufo * fn;
			V[C2][kk] = vn[C2]; Fv2[kk] = fn;
		}

		const float vp0 = Vp0[kk], vp1 = Vp1[kk], vp2 = Vp2[kk];
		float ci[3];
		if constexpr (SIsC0)
		{
			ci[0] = ((vp2 - Vp_mA[kk]) - vp1) + Vp1[kk + 1];
			ci[1] = ((vp0 - Vp0[kk + 1]) - vp2) + vn[2];
			ci[2] = ((vp1 - vn[1]) - vp0) + Vp_mB[kk];
		}
		else
		{
			ci[0] = ((vp2 - vn[2]) - vp1) + Vp1[kk + 1];
			ci[1] = ((vp0 - Vp0[kk + 1]) - vp2) + Vp_mA[kk];
			ci[2] = ((vp1 - Vp_mB[kk]) - vp0) + vn[0];
		}
		float* Ip[3] = {Ip0, Ip1, Ip2};
		Ip[L][kk] = cI.vvL[lI] * ip[L] + cI.agL[lI] * ci[L];
		{
			const float f = Fi1[kk];
			const float fn = f + cI.ag1[lI] * ci[C1];
			Ip[C1][kk] = (ip[C1] - cI.ufo1[lI] * f) + cI.ufn1[lI] * fn;
			Fi1[kk] = fn;
		}
		{
			const float f = Fi2[kk];
			const float fn = f + cI.ag2[lI] * ci[C2];
			const float ufo = cI.ufo2[lI];
			Ip[C2][kk] = (cI.uvv2[lI] * ip[C2] - ufo * f) + ufo * fn;
			Fi2[kk] = fn;
		}
	};
#if defined(OPENEMS_CPU_HAS_NEON)
	if (((k - svK0) & 3u) == 0 && ((k - siK0) & 3u) == 0 && k + 4 <= fk1)
	{
		const Engine_CPU_Kernel::Upml1AxisChunk* chV = chunksV + ((k - svK0) >> 2);
		const Engine_CPU_Kernel::Upml1AxisChunk* chI = chunksI + ((k - siK0) >> 2);
		float32x4_t i0_prev = vdupq_n_f32(I0[k > 0 ? k - 1 : 0]);
		float32x4_t i1_prev = vdupq_n_f32(I1[k > 0 ? k - 1 : 0]);
		float32x4_t vp0c = vld1q_f32(Vp0 + k);
		float32x4_t vp1c = vld1q_f32(Vp1 + k);

		auto step = [&](unsigned int kk, const Engine_CPU_Kernel::Upml1AxisChunk& cV, const Engine_CPU_Kernel::Upml1AxisChunk& cI,
		                float32x4_t vp0_cur, float32x4_t vp1_cur, float32x4_t vp0_zp, float32x4_t vp1_zp) ENGINE_CPU_LAMBDA_INLINE {
			const float32x4_t i0c = vld1q_f32(I0 + kk);
			const float32x4_t i1c = vld1q_f32(I1 + kk);
			const float32x4_t i2c = vld1q_f32(I2 + kk);
			const float32x4_t i0_zm = vextq_f32(i0_prev, i0c, 3);
			const float32x4_t i1_zm = vextq_f32(i1_prev, i1c, 3);
			i0_prev = i0c;
			i1_prev = i1c;

			const float32x4_t imA = vld1q_f32(I_mA + kk);
			const float32x4_t imB = vld1q_f32(I_mB + kk);
			const float32x4_t ip[3] = {vld1q_f32(Ip0 + kk), vld1q_f32(Ip1 + kk), vld1q_f32(Ip2 + kk)};

			float32x4_t cv[3];
			if constexpr (SIsC0)
			{
				cv[0] = vaddq_f32(vsubq_f32(vsubq_f32(i2c, imA), i1c), i1_zm);
				cv[1] = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), ip[2]);
				cv[2] = vaddq_f32(vsubq_f32(vsubq_f32(i1c, ip[1]), i0c), imB);
			}
			else
			{
				cv[0] = vaddq_f32(vsubq_f32(vsubq_f32(i2c, ip[2]), i1c), i1_zm);
				cv[1] = vaddq_f32(vsubq_f32(vsubq_f32(i0c, i0_zm), i2c), imA);
				cv[2] = vaddq_f32(vsubq_f32(vsubq_f32(i1c, imB), i0c), ip[0]);
			}

			float* V[3] = {V0, V1, V2};
			float32x4_t vn[3];
			vn[L] = vaddq_f32(vmulq_f32(vld1q_f32(cV.vvL), vld1q_f32(V[L] + kk)), vmulq_f32(vld1q_f32(cV.agL), cv[L]));
			vst1q_f32(V[L] + kk, vn[L]);
			{
				const float32x4_t f = vld1q_f32(Fv1 + kk);
				const float32x4_t fn = vaddq_f32(f, vmulq_f32(vld1q_f32(cV.ag1), cv[C1]));
				vn[C1] = vaddq_f32(vsubq_f32(vld1q_f32(V[C1] + kk), vmulq_f32(vld1q_f32(cV.ufo1), f)), vmulq_f32(vld1q_f32(cV.ufn1), fn));
				vst1q_f32(V[C1] + kk, vn[C1]);
				vst1q_f32(Fv1 + kk, fn);
			}
			{
				const float32x4_t f = vld1q_f32(Fv2 + kk);
				const float32x4_t fn = vaddq_f32(f, vmulq_f32(vld1q_f32(cV.ag2), cv[C2]));
				const float32x4_t ufo = vld1q_f32(cV.ufo2);
				vn[C2] = vaddq_f32(vsubq_f32(vmulq_f32(vld1q_f32(cV.uvv2), vld1q_f32(V[C2] + kk)), vmulq_f32(ufo, f)), vmulq_f32(ufo, fn));
				vst1q_f32(V[C2] + kk, vn[C2]);
				vst1q_f32(Fv2 + kk, fn);
			}

			const float32x4_t vp2c = vld1q_f32(Vp2 + kk);
			const float32x4_t vpmA = vld1q_f32(Vp_mA + kk);
			const float32x4_t vpmB = vld1q_f32(Vp_mB + kk);

			float32x4_t ci[3];
			if constexpr (SIsC0)
			{
				ci[0] = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vpmA), vp1_cur), vp1_zp);
				ci[1] = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vn[2]);
				ci[2] = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vn[1]), vp0_cur), vpmB);
			}
			else
			{
				ci[0] = vaddq_f32(vsubq_f32(vsubq_f32(vp2c, vn[2]), vp1_cur), vp1_zp);
				ci[1] = vaddq_f32(vsubq_f32(vsubq_f32(vp0_cur, vp0_zp), vp2c), vpmA);
				ci[2] = vaddq_f32(vsubq_f32(vsubq_f32(vp1_cur, vpmB), vp0_cur), vn[0]);
			}

			float* Ip[3] = {Ip0, Ip1, Ip2};
			vst1q_f32(Ip[L] + kk, vaddq_f32(vmulq_f32(vld1q_f32(cI.vvL), ip[L]), vmulq_f32(vld1q_f32(cI.agL), ci[L])));
			{
				const float32x4_t f = vld1q_f32(Fi1 + kk);
				const float32x4_t fn = vaddq_f32(f, vmulq_f32(vld1q_f32(cI.ag1), ci[C1]));
				vst1q_f32(Ip[C1] + kk, vaddq_f32(vsubq_f32(ip[C1], vmulq_f32(vld1q_f32(cI.ufo1), f)), vmulq_f32(vld1q_f32(cI.ufn1), fn)));
				vst1q_f32(Fi1 + kk, fn);
			}
			{
				const float32x4_t f = vld1q_f32(Fi2 + kk);
				const float32x4_t fn = vaddq_f32(f, vmulq_f32(vld1q_f32(cI.ag2), ci[C2]));
				const float32x4_t ufo = vld1q_f32(cI.ufo2);
				vst1q_f32(Ip[C2] + kk, vaddq_f32(vsubq_f32(vmulq_f32(vld1q_f32(cI.uvv2), ip[C2]), vmulq_f32(ufo, f)), vmulq_f32(ufo, fn)));
				vst1q_f32(Fi2 + kk, fn);
			}
		};

		for (; k + 8 <= fk1; k += 4, ++chV, ++chI)
		{
			const float32x4_t vp0n = vld1q_f32(Vp0 + k + 4);
			const float32x4_t vp1n = vld1q_f32(Vp1 + k + 4);
			step(k, *chV, *chI, vp0c, vp1c, vextq_f32(vp0c, vp0n, 1), vextq_f32(vp1c, vp1n, 1));
			vp0c = vp0n;
			vp1c = vp1n;
		}
		if (k + 4 <= fk1)
		{
			step(k, *chV, *chI, vp0c, vp1c, vld1q_f32(Vp0 + k + 1), vld1q_f32(Vp1 + k + 1));
			k += 4;
		}
	}
#endif
	for (; k < fk1; ++k)
		scalarOne(k, I0[k > 0 ? k - 1 : 0], I1[k > 0 ? k - 1 : 0]);
}

// ============================================================================
// Per-segment and per-line dispatchers (tiny stack, clean calls to leaf kernels)
// ============================================================================

static inline void ExecVoltageSeg(const Engine_CPU_Kernel& k, const unsigned int pos[3], size_t base, size_t line,
                                  int c0, int c1, int c2, ptrdiff_t d0, ptrdiff_t d1,
                                  const Engine_CPU_Kernel::FastSeg& seg, unsigned int fk0, unsigned int fk1, bool uniAll)
{
	if (seg.cls == Engine_CPU_Kernel::FastSeg::FALLBACK)
	{
		UpdateVoltagesLineRange(k, pos, base, line, fk0, fk1);
		return;
	}
	float* V0 = k.field[0] + c0*k.sN + base;
	float* V1 = k.field[0] + c1*k.sN + base;
	float* V2 = k.field[0] + c2*k.sN + base;
	const float* I0 = k.field[1] + c0*k.sN + base;
	const float* I1 = k.field[1] + c1*k.sN + base;
	const float* I2 = k.field[1] + c2*k.sN + base;
	const Engine_CPU_Kernel::Component& cc0 = k.comp[0][c0];
	const Engine_CPU_Kernel::Component& cc1 = k.comp[0][c1];
	const Engine_CPU_Kernel::Component& cc2 = k.comp[0][c2];
	switch (seg.cls)
	{
	case Engine_CPU_Kernel::FastSeg::LOSSLESS:
		if (uniAll) UpdateVoltagesFused<false, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		else        UpdateVoltagesFused<false, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		break;
	case Engine_CPU_Kernel::FastSeg::LOSSY:
		if (uniAll) UpdateVoltagesFused<true, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		else        UpdateVoltagesFused<true, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		break;
	case Engine_CPU_Kernel::FastSeg::UPML_1AXIS:
	{
		const Engine_CPU_Kernel::FastUpml& up = k.fastUpml[0][seg.aux];
		const int cA = (seg.mask + 1) % 3, cB = (seg.mask + 2) % 3;
		const Engine_CPU_Kernel::Component* cca[3] = {&cc0, &cc1, &cc2};
		float* F1 = cca[cA]->state + (ptrdiff_t)up.stateOff[cA];
		float* F2 = cca[cB]->state + (ptrdiff_t)up.stateOff[cB];
		if (seg.mask == 0)
		{
			if (uniAll) UpdateUpml1Axis<false, 0, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
			else        UpdateUpml1Axis<false, 0, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		}
		else if (seg.mask == 1)
		{
			if (uniAll) UpdateUpml1Axis<false, 1, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
			else        UpdateUpml1Axis<false, 1, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		}
		else
		{
			if (uniAll) UpdateUpml1Axis<false, 2, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
			else        UpdateUpml1Axis<false, 2, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		}
		break;
	}
	case Engine_CPU_Kernel::FastSeg::UPML_VEC_1AXIS:
	{
		const Engine_CPU_Kernel::FastUpmlVec& fv = k.fastUpmlVec1[0][seg.aux];
		const int cA = (seg.mask + 1) % 3, cB = (seg.mask + 2) % 3;
		const Engine_CPU_Kernel::Component* cca[3] = {&cc0, &cc1, &cc2};
		float* F1 = cca[cA]->state + (ptrdiff_t)fv.stateOff[cA];
		float* F2 = cca[cB]->state + (ptrdiff_t)fv.stateOff[cB];
		if (seg.mask == 0)      UpdateUpmlVec1Axis<false, 0>(fk0, fk1, seg.k0, k.upml1AxisChunks[0] + fv.chunkOff, V0, V1, V2, I0, I1, I2, d0, d1, F1, F2);
		else if (seg.mask == 1) UpdateUpmlVec1Axis<false, 1>(fk0, fk1, seg.k0, k.upml1AxisChunks[0] + fv.chunkOff, V0, V1, V2, I0, I1, I2, d0, d1, F1, F2);
		else                    UpdateUpmlVec1Axis<false, 2>(fk0, fk1, seg.k0, k.upml1AxisChunks[0] + fv.chunkOff, V0, V1, V2, I0, I1, I2, d0, d1, F1, F2);
		break;
	}
	case Engine_CPU_Kernel::FastSeg::UPML_VEC:
	{
		const Engine_CPU_Kernel::FastUpmlVec& fv = k.fastUpmlVec[0][seg.aux];
		float* const F0 = cc0.state + (ptrdiff_t)fv.stateOff[0];
		float* const F1 = cc1.state + (ptrdiff_t)fv.stateOff[1];
		float* const F2 = cc2.state + (ptrdiff_t)fv.stateOff[2];
		switch (seg.slab)
		{
		case 1: UpdateUpmlVec<false, 1>(fk0, fk1, seg.k0, k.upmlChunks[0] + fv.chunkOff, V0, V1, V2, I0, I1, I2, d0, d1, F0, F1, F2); break;
		case 2: UpdateUpmlVec<false, 2>(fk0, fk1, seg.k0, k.upmlChunks[0] + fv.chunkOff, V0, V1, V2, I0, I1, I2, d0, d1, F0, F1, F2); break;
		case 3: UpdateUpmlVec<false, 3>(fk0, fk1, seg.k0, k.upmlChunks[0] + fv.chunkOff, V0, V1, V2, I0, I1, I2, d0, d1, F0, F1, F2); break;
		default: UpdateUpmlVec<false, 0>(fk0, fk1, seg.k0, k.upmlChunks[0] + fv.chunkOff, V0, V1, V2, I0, I1, I2, d0, d1, F0, F1, F2); break;
		}
		break;
	}
	case Engine_CPU_Kernel::FastSeg::UPML:
	{
		const Engine_CPU_Kernel::FastUpml& up = k.fastUpml[0][seg.aux];
		float* F0 = (seg.mask & 1) ? (cc0.state + (ptrdiff_t)up.stateOff[0]) : nullptr;
		float* F1 = (seg.mask & 2) ? (cc1.state + (ptrdiff_t)up.stateOff[1]) : nullptr;
		float* F2 = (seg.mask & 4) ? (cc2.state + (ptrdiff_t)up.stateOff[2]) : nullptr;
#if defined(OPENEMS_CPU_HAS_NEON)
		if (uniAll && seg.mask==7) UpdateUpmlFused<false, true, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F0, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		else
#endif
		if (uniAll) UpdateUpmlFused<false, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F0, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		else        UpdateUpmlFused<false, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, up, F0, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		break;
	}
	case Engine_CPU_Kernel::FastSeg::UPML_PROFILE:
	{
		const Engine_CPU_Kernel::FastProf& fp = k.fastProf[0][seg.aux];
		if (uniAll) UpdateProfFused<false, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, fp, cc0, cc1, cc2);
		else        UpdateProfFused<false, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, fp, cc0, cc1, cc2);
		break;
	}
	case Engine_CPU_Kernel::FastSeg::MIXED:
		if (uniAll) UpdateMixedFused<false, true>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		else        UpdateMixedFused<false, false>(fk0, fk1, V0, V1, V2, I0, I1, I2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		break;
	default:
		UpdateVoltagesLineRange(k, pos, base, line, fk0, fk1);
		break;
	}
}

static inline void ExecCurrentSeg(const Engine_CPU_Kernel& k, const unsigned int pos[3], size_t base, size_t line,
                                  int c0, int c1, int c2, ptrdiff_t d0, ptrdiff_t d1,
                                  const Engine_CPU_Kernel::FastSeg& seg, unsigned int fk0, unsigned int fk1, bool uniAll)
{
	if (seg.cls == Engine_CPU_Kernel::FastSeg::FALLBACK)
	{
		UpdateCurrentsLineRange(k, pos, base, line, fk0, fk1);
		return;
	}
	float* I0 = k.field[1] + c0*k.sN + base;
	float* I1 = k.field[1] + c1*k.sN + base;
	float* I2 = k.field[1] + c2*k.sN + base;
	const float* V0 = k.field[0] + c0*k.sN + base;
	const float* V1 = k.field[0] + c1*k.sN + base;
	const float* V2 = k.field[0] + c2*k.sN + base;
	const Engine_CPU_Kernel::Component& cc0 = k.comp[1][c0];
	const Engine_CPU_Kernel::Component& cc1 = k.comp[1][c1];
	const Engine_CPU_Kernel::Component& cc2 = k.comp[1][c2];
	switch (seg.cls)
	{
	case Engine_CPU_Kernel::FastSeg::LOSSLESS:
		if (uniAll) UpdateCurrentsFused<false, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		else        UpdateCurrentsFused<false, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		break;
	case Engine_CPU_Kernel::FastSeg::LOSSY:
		if (uniAll) UpdateCurrentsFused<true, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		else        UpdateCurrentsFused<true, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		break;
	case Engine_CPU_Kernel::FastSeg::UPML_1AXIS:
	{
		const Engine_CPU_Kernel::FastUpml& up = k.fastUpml[1][seg.aux];
		const int cA = (seg.mask + 1) % 3, cB = (seg.mask + 2) % 3;
		const Engine_CPU_Kernel::Component* cca[3] = {&cc0, &cc1, &cc2};
		float* F1 = cca[cA]->state + (ptrdiff_t)up.stateOff[cA];
		float* F2 = cca[cB]->state + (ptrdiff_t)up.stateOff[cB];
		if (seg.mask == 0)
		{
			if (uniAll) UpdateUpml1Axis<true, 0, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
			else        UpdateUpml1Axis<true, 0, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		}
		else if (seg.mask == 1)
		{
			if (uniAll) UpdateUpml1Axis<true, 1, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
			else        UpdateUpml1Axis<true, 1, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		}
		else
		{
			if (uniAll) UpdateUpml1Axis<true, 2, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
			else        UpdateUpml1Axis<true, 2, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		}
		break;
	}
	case Engine_CPU_Kernel::FastSeg::UPML_VEC_1AXIS:
	{
		const Engine_CPU_Kernel::FastUpmlVec& fv = k.fastUpmlVec1[1][seg.aux];
		const int cA = (seg.mask + 1) % 3, cB = (seg.mask + 2) % 3;
		const Engine_CPU_Kernel::Component* cca[3] = {&cc0, &cc1, &cc2};
		float* F1 = cca[cA]->state + (ptrdiff_t)fv.stateOff[cA];
		float* F2 = cca[cB]->state + (ptrdiff_t)fv.stateOff[cB];
		if (seg.mask == 0)      UpdateUpmlVec1Axis<true, 0>(fk0, fk1, seg.k0, k.upml1AxisChunks[1] + fv.chunkOff, I0, I1, I2, V0, V1, V2, d0, d1, F1, F2);
		else if (seg.mask == 1) UpdateUpmlVec1Axis<true, 1>(fk0, fk1, seg.k0, k.upml1AxisChunks[1] + fv.chunkOff, I0, I1, I2, V0, V1, V2, d0, d1, F1, F2);
		else                    UpdateUpmlVec1Axis<true, 2>(fk0, fk1, seg.k0, k.upml1AxisChunks[1] + fv.chunkOff, I0, I1, I2, V0, V1, V2, d0, d1, F1, F2);
		break;
	}
	case Engine_CPU_Kernel::FastSeg::UPML_VEC:
	{
		const Engine_CPU_Kernel::FastUpmlVec& fv = k.fastUpmlVec[1][seg.aux];
		float* const F0 = cc0.state + (ptrdiff_t)fv.stateOff[0];
		float* const F1 = cc1.state + (ptrdiff_t)fv.stateOff[1];
		float* const F2 = cc2.state + (ptrdiff_t)fv.stateOff[2];
		switch (seg.slab)
		{
		case 1: UpdateUpmlVec<true, 1>(fk0, fk1, seg.k0, k.upmlChunks[1] + fv.chunkOff, I0, I1, I2, V0, V1, V2, d0, d1, F0, F1, F2); break;
		case 2: UpdateUpmlVec<true, 2>(fk0, fk1, seg.k0, k.upmlChunks[1] + fv.chunkOff, I0, I1, I2, V0, V1, V2, d0, d1, F0, F1, F2); break;
		case 3: UpdateUpmlVec<true, 3>(fk0, fk1, seg.k0, k.upmlChunks[1] + fv.chunkOff, I0, I1, I2, V0, V1, V2, d0, d1, F0, F1, F2); break;
		default: UpdateUpmlVec<true, 0>(fk0, fk1, seg.k0, k.upmlChunks[1] + fv.chunkOff, I0, I1, I2, V0, V1, V2, d0, d1, F0, F1, F2); break;
		}
		break;
	}
	case Engine_CPU_Kernel::FastSeg::UPML:
	{
		const Engine_CPU_Kernel::FastUpml& up = k.fastUpml[1][seg.aux];
		float* F0 = (seg.mask & 1) ? (cc0.state + (ptrdiff_t)up.stateOff[0]) : nullptr;
		float* F1 = (seg.mask & 2) ? (cc1.state + (ptrdiff_t)up.stateOff[1]) : nullptr;
		float* F2 = (seg.mask & 4) ? (cc2.state + (ptrdiff_t)up.stateOff[2]) : nullptr;
#if defined(OPENEMS_CPU_HAS_NEON)
		if (uniAll && seg.mask==7) UpdateUpmlFused<true, true, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F0, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		else
#endif
		if (uniAll) UpdateUpmlFused<true, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F0, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		else        UpdateUpmlFused<true, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, up, F0, F1, F2, cc0.gf, cc1.gf, cc2.gf);
		break;
	}
	case Engine_CPU_Kernel::FastSeg::UPML_PROFILE:
	{
		const Engine_CPU_Kernel::FastProf& fp = k.fastProf[1][seg.aux];
		if (uniAll) UpdateProfFused<true, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, fp, cc0, cc1, cc2);
		else        UpdateProfFused<true, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, fp, cc0, cc1, cc2);
		break;
	}
	case Engine_CPU_Kernel::FastSeg::MIXED:
		if (uniAll) UpdateMixedFused<true, true>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		else        UpdateMixedFused<true, false>(fk0, fk1, I0, I1, I2, V0, V1, V2, d0, d1, seg, cc0.gf, cc1.gf, cc2.gf);
		break;
	default:
		UpdateCurrentsLineRange(k, pos, base, line, fk0, fk1);
		break;
	}
}

static inline void UpdateVoltagesLine(const Engine_CPU_Kernel& k, const unsigned int pos[3], size_t base, size_t line,
                                      unsigned int r0, unsigned int r1, int c0, int c1, int c2, bool uniAll)
{
	if (r0 >= r1)
		return;
	const uint64_t sBeg = k.fastFirst[0][line];
	const uint64_t sEnd = k.fastFirst[0][line + 1];
	const ptrdiff_t d0 = -(ptrdiff_t)(pos[c0] > 0 ? k.s[c0] : 0);
	const ptrdiff_t d1 = -(ptrdiff_t)(pos[c1] > 0 ? k.s[c1] : 0);
	for (uint64_t i = sBeg; i < sEnd; ++i)
	{
		const Engine_CPU_Kernel::FastSeg& seg = k.fastSegs[0][i];
		const unsigned int fk0 = Max(seg.k0, r0);
		const unsigned int fk1 = Min(seg.k1, r1);
		if (fk0 < fk1)
			ExecVoltageSeg(k, pos, base, line, c0, c1, c2, d0, d1, seg, fk0, fk1, uniAll);
	}
}

static inline void UpdateCurrentsLine(const Engine_CPU_Kernel& k, const unsigned int pos[3], size_t base, size_t line,
                                      unsigned int r0, unsigned int r1, int c0, int c1, int c2, bool uniAll)
{
	if (r0 >= r1)
		return;
	const uint64_t sBeg = k.fastFirst[1][line];
	const uint64_t sEnd = k.fastFirst[1][line + 1];
	const ptrdiff_t d0 = (ptrdiff_t)k.s[c0];
	const ptrdiff_t d1 = (ptrdiff_t)k.s[c1];
	for (uint64_t i = sBeg; i < sEnd; ++i)
	{
		const Engine_CPU_Kernel::FastSeg& seg = k.fastSegs[1][i];
		const unsigned int fk0 = Max(seg.k0, r0);
		const unsigned int fk1 = Min(seg.k1, r1);
		if (fk0 < fk1)
			ExecCurrentSeg(k, pos, base, line, c0, c1, c2, d0, d1, seg, fk0, fk1, uniAll);
	}
}

//! Lockstep fused update of V(s, m) on [vf0, vf1) and I(s-1, m) on [if0, if1) (s > 0 guaranteed)
template <bool SIsC0>
static inline void UpdateVILine(const Engine_CPU_Kernel& k, const unsigned int posV[3], const unsigned int posI[3],
                                size_t baseV, size_t baseI, size_t lineV, size_t lineI,
                                unsigned int vf0, unsigned int vf1, unsigned int if0, unsigned int if1,
                                int c0, int c1, int c2, bool uniV, bool uniI)
{
	const unsigned int cf0 = Max(vf0, if0);
	const unsigned int cf1 = Min(vf1, if1);
	if (cf0 >= cf1)
	{
		UpdateVoltagesLine(k, posV, baseV, lineV, vf0, vf1, c0, c1, c2, uniV);
		UpdateCurrentsLine(k, posI, baseI, lineI, if0, if1, c0, c1, c2, uniI);
		return;
	}
	if (vf0 < cf0) UpdateVoltagesLine(k, posV, baseV, lineV, vf0, cf0, c0, c1, c2, uniV);
	if (if0 < cf0) UpdateCurrentsLine(k, posI, baseI, lineI, if0, cf0, c0, c1, c2, uniI);

	const ptrdiff_t d0V = -(ptrdiff_t)(posV[c0] > 0 ? k.s[c0] : 0);
	const ptrdiff_t d1V = -(ptrdiff_t)(posV[c1] > 0 ? k.s[c1] : 0);
	const ptrdiff_t d0I = (ptrdiff_t)k.s[c0];
	const ptrdiff_t d1I = (ptrdiff_t)k.s[c1];
	const ptrdiff_t dMv = SIsC0 ? d1V : d0V;
	const ptrdiff_t dMi = SIsC0 ? d1I : d0I;

	VILineCtx ctx;
	ctx.nF = k.numLines[k.F];
	ctx.V0 = k.field[0] + c0*k.sN + baseV;
	ctx.V1 = k.field[0] + c1*k.sN + baseV;
	ctx.V2 = k.field[0] + c2*k.sN + baseV;
	ctx.I0 = k.field[1] + c0*k.sN + baseV;
	ctx.I1 = k.field[1] + c1*k.sN + baseV;
	ctx.I2 = k.field[1] + c2*k.sN + baseV;
	ctx.Vp0 = k.field[0] + c0*k.sN + baseI;
	ctx.Vp1 = k.field[0] + c1*k.sN + baseI;
	ctx.Vp2 = k.field[0] + c2*k.sN + baseI;
	ctx.Ip0 = k.field[1] + c0*k.sN + baseI;
	ctx.Ip1 = k.field[1] + c1*k.sN + baseI;
	ctx.Ip2 = k.field[1] + c2*k.sN + baseI;
	ctx.I_mA = ctx.I2 + dMv;
	ctx.I_mB = (SIsC0 ? ctx.I0 : ctx.I1) + dMv;
	ctx.Vp_mA = ctx.Vp2 + dMi;
	ctx.Vp_mB = (SIsC0 ? ctx.Vp0 : ctx.Vp1) + dMi;
	ctx.gfv0 = k.comp[0][c0].gf; ctx.gfv1 = k.comp[0][c1].gf; ctx.gfv2 = k.comp[0][c2].gf;
	ctx.gfi0 = k.comp[1][c0].gf; ctx.gfi1 = k.comp[1][c1].gf; ctx.gfi2 = k.comp[1][c2].gf;

	const uint64_t viBeg = k.viFirst[lineV];
	const uint64_t viEnd = k.viFirst[lineV + 1];
	for (uint64_t idx = viBeg; idx < viEnd; ++idx)
	{
		const Engine_CPU_Kernel::VISeg& vs = k.viSegs[idx];
		const unsigned int posK = Max(vs.k0, cf0);
		const unsigned int nextK = Min(vs.k1, cf1);
		if (posK >= nextK)
			continue;
		switch (vs.op)
		{
		case Engine_CPU_Kernel::VISeg::LL_LL:
		{
			const Engine_CPU_Kernel::FastSeg& sv = k.fastSegs[0][vs.idxV];
			const Engine_CPU_Kernel::FastSeg& si = k.fastSegs[1][vs.idxI];
			if (uniV) UpdateVIFused<false, false, SIsC0, true>(posK, nextK, ctx, sv, si);
			else      UpdateVIFused<false, false, SIsC0, false>(posK, nextK, ctx, sv, si);
			break;
		}
		case Engine_CPU_Kernel::VISeg::LY_LL:
		{
			const Engine_CPU_Kernel::FastSeg& sv = k.fastSegs[0][vs.idxV];
			const Engine_CPU_Kernel::FastSeg& si = k.fastSegs[1][vs.idxI];
			if (uniV) UpdateVIFused<true, false, SIsC0, true>(posK, nextK, ctx, sv, si);
			else      UpdateVIFused<true, false, SIsC0, false>(posK, nextK, ctx, sv, si);
			break;
		}
		case Engine_CPU_Kernel::VISeg::LY_LY:
		{
			const Engine_CPU_Kernel::FastSeg& sv = k.fastSegs[0][vs.idxV];
			const Engine_CPU_Kernel::FastSeg& si = k.fastSegs[1][vs.idxI];
			if (uniV) UpdateVIFused<true, true, SIsC0, true>(posK, nextK, ctx, sv, si);
			else      UpdateVIFused<true, true, SIsC0, false>(posK, nextK, ctx, sv, si);
			break;
		}
		case Engine_CPU_Kernel::VISeg::UPML1AXIS_UPML1AXIS:
		{
			const Engine_CPU_Kernel::FastSeg& sv = k.fastSegs[0][vs.idxV];
			const Engine_CPU_Kernel::FastSeg& si = k.fastSegs[1][vs.idxI];
			const Engine_CPU_Kernel::FastUpml& upv = k.fastUpml[0][sv.aux];
			const Engine_CPU_Kernel::FastUpml& upi = k.fastUpml[1][si.aux];
			const int cA = (vs.aux + 1) % 3, cB = (vs.aux + 2) % 3;
			const int cmap[3] = {c0, c1, c2};
			float* Fv1 = k.comp[0][cmap[cA]].state + (ptrdiff_t)upv.stateOff[cA];
			float* Fv2 = k.comp[0][cmap[cB]].state + (ptrdiff_t)upv.stateOff[cB];
			float* Fi1 = k.comp[1][cmap[cA]].state + (ptrdiff_t)upi.stateOff[cA];
			float* Fi2 = k.comp[1][cmap[cB]].state + (ptrdiff_t)upi.stateOff[cB];
			if (vs.aux == 0)
			{
				if (uniV) UpdateVIUpml1Axis<0, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv1, Fv2, Fi1, Fi2);
				else      UpdateVIUpml1Axis<0, SIsC0, false>(posK, nextK, ctx, sv, si, upv, upi, Fv1, Fv2, Fi1, Fi2);
			}
			else if (vs.aux == 1)
			{
				if (uniV) UpdateVIUpml1Axis<1, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv1, Fv2, Fi1, Fi2);
				else      UpdateVIUpml1Axis<1, SIsC0, false>(posK, nextK, ctx, sv, si, upv, upi, Fv1, Fv2, Fi1, Fi2);
			}
			else
			{
				if (uniV) UpdateVIUpml1Axis<2, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv1, Fv2, Fi1, Fi2);
				else      UpdateVIUpml1Axis<2, SIsC0, false>(posK, nextK, ctx, sv, si, upv, upi, Fv1, Fv2, Fi1, Fi2);
			}
			break;
		}
		case Engine_CPU_Kernel::VISeg::UPMLVEC1_UPMLVEC1:
		{
			const Engine_CPU_Kernel::FastSeg& sv = k.fastSegs[0][vs.idxV];
			const Engine_CPU_Kernel::FastSeg& si = k.fastSegs[1][vs.idxI];
			const Engine_CPU_Kernel::FastUpmlVec& fv = k.fastUpmlVec1[0][sv.aux];
			const Engine_CPU_Kernel::FastUpmlVec& fi = k.fastUpmlVec1[1][si.aux];
			const int cA = (vs.aux + 1) % 3, cB = (vs.aux + 2) % 3;
			const int cmap[3] = {c0, c1, c2};
			float* Fv1 = k.comp[0][cmap[cA]].state + (ptrdiff_t)fv.stateOff[cA];
			float* Fv2 = k.comp[0][cmap[cB]].state + (ptrdiff_t)fv.stateOff[cB];
			float* Fi1 = k.comp[1][cmap[cA]].state + (ptrdiff_t)fi.stateOff[cA];
			float* Fi2 = k.comp[1][cmap[cB]].state + (ptrdiff_t)fi.stateOff[cB];
			if (vs.aux == 0)
				UpdateVIUpmlVec1Axis<0, SIsC0>(posK, nextK, ctx, sv.k0, si.k0, k.upml1AxisChunks[0] + fv.chunkOff, k.upml1AxisChunks[1] + fi.chunkOff, Fv1, Fv2, Fi1, Fi2);
			else if (vs.aux == 1)
				UpdateVIUpmlVec1Axis<1, SIsC0>(posK, nextK, ctx, sv.k0, si.k0, k.upml1AxisChunks[0] + fv.chunkOff, k.upml1AxisChunks[1] + fi.chunkOff, Fv1, Fv2, Fi1, Fi2);
			else
				UpdateVIUpmlVec1Axis<2, SIsC0>(posK, nextK, ctx, sv.k0, si.k0, k.upml1AxisChunks[0] + fv.chunkOff, k.upml1AxisChunks[1] + fi.chunkOff, Fv1, Fv2, Fi1, Fi2);
			break;
		}
		case Engine_CPU_Kernel::VISeg::UPML3_UPML3:
		{
			const Engine_CPU_Kernel::FastSeg& sv = k.fastSegs[0][vs.idxV];
			const Engine_CPU_Kernel::FastSeg& si = k.fastSegs[1][vs.idxI];
			const Engine_CPU_Kernel::FastUpml& upv = k.fastUpml[0][sv.aux];
			const Engine_CPU_Kernel::FastUpml& upi = k.fastUpml[1][si.aux];
			float* Fv[3] = {
				k.comp[0][c0].state + (ptrdiff_t)upv.stateOff[0],
				k.comp[0][c1].state + (ptrdiff_t)upv.stateOff[1],
				k.comp[0][c2].state + (ptrdiff_t)upv.stateOff[2]
			};
			float* Fi[3] = {
				k.comp[1][c0].state + (ptrdiff_t)upi.stateOff[0],
				k.comp[1][c1].state + (ptrdiff_t)upi.stateOff[1],
				k.comp[1][c2].state + (ptrdiff_t)upi.stateOff[2]
			};
			if (!uniV) UpdateVIUpml3Fused<0, SIsC0, false>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi);
			else
			switch (vs.slab)
			{
			case 1: UpdateVIUpml3Fused<1, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi); break;
			case 2: UpdateVIUpml3Fused<2, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi); break;
			case 3: UpdateVIUpml3Fused<3, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi); break;
			default: UpdateVIUpml3Fused<0, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi); break;
			}
			break;
		}
		case Engine_CPU_Kernel::VISeg::UPMLVEC_UPMLVEC:
		{
			const Engine_CPU_Kernel::FastSeg& sv = k.fastSegs[0][vs.idxV];
			const Engine_CPU_Kernel::FastSeg& si = k.fastSegs[1][vs.idxI];
			const Engine_CPU_Kernel::FastUpmlVec& fv = k.fastUpmlVec[0][sv.aux];
			const Engine_CPU_Kernel::FastUpmlVec& fi = k.fastUpmlVec[1][si.aux];
			float* Fv[3] = {
				k.comp[0][c0].state + (ptrdiff_t)fv.stateOff[0],
				k.comp[0][c1].state + (ptrdiff_t)fv.stateOff[1],
				k.comp[0][c2].state + (ptrdiff_t)fv.stateOff[2]
			};
			float* Fi[3] = {
				k.comp[1][c0].state + (ptrdiff_t)fi.stateOff[0],
				k.comp[1][c1].state + (ptrdiff_t)fi.stateOff[1],
				k.comp[1][c2].state + (ptrdiff_t)fi.stateOff[2]
			};
			switch (vs.slab)
			{
			case 1: UpdateVIUpmlVec<1, SIsC0>(posK, nextK, ctx, sv.k0, si.k0, k.upmlChunks[0] + fv.chunkOff, k.upmlChunks[1] + fi.chunkOff, Fv, Fi); break;
			case 2: UpdateVIUpmlVec<2, SIsC0>(posK, nextK, ctx, sv.k0, si.k0, k.upmlChunks[0] + fv.chunkOff, k.upmlChunks[1] + fi.chunkOff, Fv, Fi); break;
			case 3: UpdateVIUpmlVec<3, SIsC0>(posK, nextK, ctx, sv.k0, si.k0, k.upmlChunks[0] + fv.chunkOff, k.upmlChunks[1] + fi.chunkOff, Fv, Fi); break;
			default: UpdateVIUpmlVec<0, SIsC0>(posK, nextK, ctx, sv.k0, si.k0, k.upmlChunks[0] + fv.chunkOff, k.upmlChunks[1] + fi.chunkOff, Fv, Fi); break;
			}
			break;
		}
		case Engine_CPU_Kernel::VISeg::UPML1_UPML1:
		{
			const Engine_CPU_Kernel::FastSeg& sv = k.fastSegs[0][vs.idxV];
			const Engine_CPU_Kernel::FastSeg& si = k.fastSegs[1][vs.idxI];
			const Engine_CPU_Kernel::FastUpml& upv = k.fastUpml[0][sv.aux];
			const Engine_CPU_Kernel::FastUpml& upi = k.fastUpml[1][si.aux];
			if (vs.aux == 0)
			{
				float* Fv = k.comp[0][c0].state + (ptrdiff_t)upv.stateOff[0];
				float* Fi = k.comp[1][c0].state + (ptrdiff_t)upi.stateOff[0];
				if (uniV) UpdateVIUpml1Fused<0, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi);
				else      UpdateVIUpml1Fused<0, SIsC0, false>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi);
			}
			else if (vs.aux == 1)
			{
				float* Fv = k.comp[0][c1].state + (ptrdiff_t)upv.stateOff[1];
				float* Fi = k.comp[1][c1].state + (ptrdiff_t)upi.stateOff[1];
				if (uniV) UpdateVIUpml1Fused<1, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi);
				else      UpdateVIUpml1Fused<1, SIsC0, false>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi);
			}
			else
			{
				float* Fv = k.comp[0][c2].state + (ptrdiff_t)upv.stateOff[2];
				float* Fi = k.comp[1][c2].state + (ptrdiff_t)upi.stateOff[2];
				if (uniV) UpdateVIUpml1Fused<2, SIsC0, true>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi);
				else      UpdateVIUpml1Fused<2, SIsC0, false>(posK, nextK, ctx, sv, si, upv, upi, Fv, Fi);
			}
			break;
		}
		default:
			if (vs.idxV != UINT32_MAX)
				ExecVoltageSeg(k, posV, baseV, lineV, c0, c1, c2, d0V, d1V, k.fastSegs[0][vs.idxV], posK, nextK, uniV);
			if (vs.idxI != UINT32_MAX)
				ExecCurrentSeg(k, posI, baseI, lineI, c0, c1, c2, d0I, d1I, k.fastSegs[1][vs.idxI], posK, nextK, uniI);
			break;
		}
	}

	if (cf1 < vf1) UpdateVoltagesLine(k, posV, baseV, lineV, cf1, vf1, c0, c1, c2, uniV);
	if (cf1 < if1) UpdateCurrentsLine(k, posI, baseI, lineI, cf1, if1, c0, c1, c2, uniI);
}

// ============================================================================
// Public kernel entry points
// ============================================================================

void UpdateVoltages(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3])
{
	const int F = k.F, S = k.S, M = k.M;
	const int c0 = (F + 1) % 3, c1 = (F + 2) % 3, c2 = F;
	const bool hasFast = (k.fastFirst[0] != nullptr);
	const bool uniAll = k.gfUniformAll[0];
	unsigned int pos[3];
	pos[F] = 0;
	for (pos[S]=start[S]; pos[S]<stop[S]; ++pos[S])
		for (pos[M]=start[M]; pos[M]<stop[M]; ++pos[M])
		{
			const size_t base = pos[S]*k.s[S] + pos[M]*k.s[M];
			const size_t line = (size_t)pos[S]*k.numLines[M] + pos[M];
			if (hasFast)
				UpdateVoltagesLine(k, pos, base, line, start[F], stop[F], c0, c1, c2, uniAll);
			else
				UpdateVoltagesLineRange(k, pos, base, line, start[F], stop[F]);
		}
}

void UpdateCurrents(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3])
{
	const int F = k.F, S = k.S, M = k.M;
	const int c0 = (F + 1) % 3, c1 = (F + 2) % 3, c2 = F;
	const bool hasFast = (k.fastFirst[1] != nullptr);
	const bool uniAll = k.gfUniformAll[1];
	unsigned int pos[3];
	pos[F] = 0;
	for (pos[S]=start[S]; pos[S]<stop[S]; ++pos[S])
		for (pos[M]=start[M]; pos[M]<stop[M]; ++pos[M])
		{
			const size_t base = pos[S]*k.s[S] + pos[M]*k.s[M];
			const size_t line = (size_t)pos[S]*k.numLines[M] + pos[M];
			if (hasFast)
				UpdateCurrentsLine(k, pos, base, line, start[F], stop[F], c0, c1, c2, uniAll);
			else
				UpdateCurrentsLineRange(k, pos, base, line, start[F], stop[F]);
		}
}

void UpdateVoltagesAndCurrents(const Engine_CPU_Kernel& k,
                               const unsigned int startV[3], const unsigned int stopV[3],
                               const unsigned int startI[3], const unsigned int stopI[3])
{
	const int F = k.F, S = k.S, M = k.M;
	const int c0 = (F + 1) % 3, c1 = (F + 2) % 3, c2 = F;
	const bool uniV = k.gfUniformAll[0];
	const bool uniI = k.gfUniformAll[1];
	const unsigned int vs0 = startV[S], vs1 = stopV[S];
	const unsigned int vm0 = startV[M], vm1 = stopV[M];
	const unsigned int vf0 = startV[F], vf1 = stopV[F];
	const unsigned int is0 = startI[S], is1 = stopI[S];
	const unsigned int im0 = startI[M], im1 = stopI[M];
	const unsigned int if0 = startI[F], if1 = stopI[F];
	const size_t nM = k.numLines[M];
	const size_t sS = k.s[S], sM = k.s[M];
	const bool sIsC0 = (S == c0);

	unsigned int posV[3] = {0, 0, 0};
	unsigned int posI[3] = {0, 0, 0};

	for (unsigned int s = vs0; s < vs1; ++s)
	{
		posV[S] = s;
		const bool doI = (s > 0) && ((s - 1) >= is0) && ((s - 1) < is1);
		if (!doI)
		{
			for (unsigned int m = vm0; m < vm1; ++m)
			{
				posV[M] = m;
				const size_t baseV = s * sS + m * sM;
				const size_t lineV = (size_t)s * nM + m;
				UpdateVoltagesLine(k, posV, baseV, lineV, vf0, vf1, c0, c1, c2, uniV);
			}
			continue;
		}

		const unsigned int sI = s - 1;
		posI[S] = sI;
		const unsigned int mPreEnd = Min(im1, vm0);
		for (unsigned int m = im0; m < mPreEnd; ++m)
		{
			posI[M] = m;
			const size_t baseI = sI * sS + m * sM;
			const size_t lineI = (size_t)sI * nM + m;
			UpdateCurrentsLine(k, posI, baseI, lineI, if0, if1, c0, c1, c2, uniI);
		}
		for (unsigned int m = vm0; m < vm1; ++m)
		{
			posV[M] = m;
			const size_t baseV = s * sS + m * sM;
			const size_t lineV = (size_t)s * nM + m;
			if (m >= im0 && m < im1)
			{
				posI[M] = m;
				const size_t baseI = sI * sS + m * sM;
				const size_t lineI = (size_t)sI * nM + m;
				if (sIsC0)
					UpdateVILine<true>(k, posV, posI, baseV, baseI, lineV, lineI, vf0, vf1, if0, if1, c0, c1, c2, uniV, uniI);
				else
					UpdateVILine<false>(k, posV, posI, baseV, baseI, lineV, lineI, vf0, vf1, if0, if1, c0, c1, c2, uniV, uniI);
			}
			else
			{
				UpdateVoltagesLine(k, posV, baseV, lineV, vf0, vf1, c0, c1, c2, uniV);
			}
		}
		const unsigned int mPostBeg = Max(im0, vm1);
		for (unsigned int m = mPostBeg; m < im1; ++m)
		{
			posI[M] = m;
			const size_t baseI = sI * sS + m * sM;
			const size_t lineI = (size_t)sI * nM + m;
			UpdateCurrentsLine(k, posI, baseI, lineI, if0, if1, c0, c1, c2, uniI);
		}
	}

	if (vs1 > 0 && (vs1 - 1) < is1)
	{
		const unsigned int sTailBeg = Max(is0, vs1 - 1);
		for (unsigned int sI = sTailBeg; sI < is1; ++sI)
		{
			posI[S] = sI;
			for (unsigned int m = im0; m < im1; ++m)
			{
				posI[M] = m;
				const size_t baseI = sI * sS + m * sM;
				const size_t lineI = (size_t)sI * nM + m;
				UpdateCurrentsLine(k, posI, baseI, lineI, if0, if1, c0, c1, c2, uniI);
			}
		}
	}
}

}
