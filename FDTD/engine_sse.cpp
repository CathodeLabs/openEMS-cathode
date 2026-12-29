/*
*	Copyright (C) 2010 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include "engine_sse.h"

// enable AltiVec mode on ppc64le in GCC's emmintrin.h
#include <boost/predef.h>
#if BOOST_ARCH_PPC_64 && BOOST_ENDIAN_LITTLE_BYTE
#define NO_WARN_X86_INTRINSICS
#include <emmintrin.h>
#endif

#ifdef __SSE2__
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

using std::cout;
using std::endl;

//! \brief construct an Engine_sse instance
//! it's the responsibility of the caller to free the returned pointer
Engine_sse* Engine_sse::New(const Operator* op, unsigned int numThreads)
{
	cout << "Create FDTD engine (" << GetTypeName(SSE) << ")" << endl;
	Engine_sse* e = new Engine_sse(op);
	e->SetNumThreads(numThreads);
	e->Init();
	return e;
}

Engine_sse::Engine_sse(const Operator* op) : Engine(op)
{
	m_type = SSE;
	f4_volt_ptr = NULL;
	f4_curr_ptr = NULL;
	numVectors =  ceil((double)numLines[2]/4.0);
}

Engine_sse::~Engine_sse()
{
	Reset();
}

void Engine_sse::Init()
{
	Engine::Init();

	// This engine uses its own SIMD arrays to represent E&M fields, so
	// free the arrays from the base class.
	delete volt_ptr;
	volt_ptr = NULL;
	delete curr_ptr;
	curr_ptr = NULL;

	f4_volt_ptr = new ArrayLib::ArrayENG<f4vector>(
		"f4_volt", {numLines[0], numLines[1], numVectors}
	);
	f4_curr_ptr = new ArrayLib::ArrayENG<f4vector>(
		"f4_curr", {numLines[0], numLines[1], numVectors}
	);
}

void Engine_sse::Reset()
{
	Engine::Reset();
	delete f4_volt_ptr;
	f4_volt_ptr = NULL;
	delete f4_curr_ptr;
	f4_curr_ptr = NULL;
}

void Engine_sse::UpdateVoltages(unsigned int startX, unsigned int numX)
{
	f4vector* __restrict f4_volt = f4_volt_ptr->data();
	const f4vector* __restrict f4_curr = f4_curr_ptr->data();
	const Coeffs_SSE_Compressed& coeffs = Op->GetCoeffsAs<Coeffs_SSE_Compressed>();

	const f4vector* __restrict vv0 = coeffs.f4_vv_Compressed[0].data();
	const f4vector* __restrict vv1 = coeffs.f4_vv_Compressed[1].data();
	const f4vector* __restrict vv2 = coeffs.f4_vv_Compressed[2].data();
	const f4vector* __restrict vi0 = coeffs.f4_vi_Compressed[0].data();
	const f4vector* __restrict vi1 = coeffs.f4_vi_Compressed[1].data();
	const f4vector* __restrict vi2 = coeffs.f4_vi_Compressed[2].data();

	const size_t v_N_shift = f4_volt_ptr->stride(0);
	const size_t i_N_shift = f4_curr_ptr->stride(0);
	const size_t v_x_stride = f4_volt_ptr->stride(1), v_y_stride = f4_volt_ptr->stride(2), v_z_stride = f4_volt_ptr->stride(3);
	const size_t i_x_stride = f4_curr_ptr->stride(1), i_y_stride = f4_curr_ptr->stride(2), i_z_stride = f4_curr_ptr->stride(3);
	const unsigned int ny = numLines[1], nv = numVectors;
	const bool unitZ = (v_z_stride==1 && i_z_stride==1 && coeffs.index.stride(2)==1);

	f4vector temp;
	for (unsigned int posX=0; posX<numX; ++posX)
	{
		const unsigned int x = startX + posX;
		const size_t i_shift0 = (x>0) ? i_x_stride : 0;
		for (unsigned int y=0; y<ny; ++y)
		{
			const size_t i_shift1 = (y>0) ? i_y_stride : 0;
			const size_t vRowOff = x*v_x_stride + y*v_y_stride;
			const size_t iRowOff = x*i_x_stride + y*i_y_stride;
			if (unitZ)
			{
				f4vector* __restrict v0 = f4_volt + vRowOff;
				f4vector* __restrict v1 = v0 + v_N_shift;
				f4vector* __restrict v2 = v1 + v_N_shift;
				const f4vector* __restrict c0 = f4_curr + iRowOff;
				const f4vector* __restrict c1 = c0 + i_N_shift;
				const f4vector* __restrict c2 = c1 + i_N_shift;
				const f4vector* __restrict c0_ym = c0 - i_shift1;
				const f4vector* __restrict c2_ym = c2 - i_shift1;
				const f4vector* __restrict c1_xm = c1 - i_shift0;
				const f4vector* __restrict c2_xm = c2 - i_shift0;
				const unsigned int* __restrict idxRow = &coeffs.index(x, y, 0);

				for (unsigned int z=1; z<nv; ++z)
				{
					const unsigned int idx = idxRow[z];
					v0[z].v *= vv0[idx].v;
					v0[z].v += vi0[idx].v * (c2[z].v - c2_ym[z].v - c1[z].v + c1[z-1].v);
					v1[z].v *= vv1[idx].v;
					v1[z].v += vi1[idx].v * (c0[z].v - c0[z-1].v - c2[z].v + c2_xm[z].v);
					v2[z].v *= vv2[idx].v;
					v2[z].v += vi2[idx].v * (c1[z].v - c1_xm[z].v - c0[z].v + c0_ym[z].v);
				}

				const unsigned int idx0 = idxRow[0];
				const unsigned int zEnd = nv - 1;
#ifdef __SSE2__
				temp.v = (__m128)_mm_slli_si128((__m128i)c1[zEnd].v, 4);
#elif defined(__aarch64__) || defined(_M_ARM64)
				vst1q_f32(temp.f, vextq_f32(vdupq_n_f32(0.0f), vld1q_f32(c1[zEnd].f), 3));
#else
				temp.f[0] = 0; temp.f[1] = c1[zEnd].f[0]; temp.f[2] = c1[zEnd].f[1]; temp.f[3] = c1[zEnd].f[2];
#endif
				v0[0].v *= vv0[idx0].v;
				v0[0].v += vi0[idx0].v * (c2[0].v - c2_ym[0].v - c1[0].v + temp.v);

#ifdef __SSE2__
				temp.v = (__m128)_mm_slli_si128((__m128i)c0[zEnd].v, 4);
#elif defined(__aarch64__) || defined(_M_ARM64)
				vst1q_f32(temp.f, vextq_f32(vdupq_n_f32(0.0f), vld1q_f32(c0[zEnd].f), 3));
#else
				temp.f[0] = 0; temp.f[1] = c0[zEnd].f[0]; temp.f[2] = c0[zEnd].f[1]; temp.f[3] = c0[zEnd].f[2];
#endif
				v1[0].v *= vv1[idx0].v;
				v1[0].v += vi1[idx0].v * (c0[0].v - temp.v - c2[0].v + c2_xm[0].v);

				v2[0].v *= vv2[idx0].v;
				v2[0].v += vi2[idx0].v * (c1[0].v - c1_xm[0].v - c0[0].v + c0_ym[0].v);
				continue;
			}
			for (unsigned int z=1; z<nv; ++z)
			{
				const unsigned int index = coeffs.index(x, y, z);
				const size_t i_pos = iRowOff + z*i_z_stride;
				size_t v_pos = vRowOff + z*v_z_stride;
				f4_volt[v_pos].v *= vv0[index].v;
				f4_volt[v_pos].v += vi0[index].v * (f4_curr[i_pos + 2*i_N_shift].v - f4_curr[i_pos + 2*i_N_shift - i_shift1].v - f4_curr[i_pos + i_N_shift].v + f4_curr[i_pos + i_N_shift - i_z_stride].v);
				v_pos += v_N_shift;
				f4_volt[v_pos].v *= vv1[index].v;
				f4_volt[v_pos].v += vi1[index].v * (f4_curr[i_pos].v - f4_curr[i_pos - i_z_stride].v - f4_curr[i_pos + 2*i_N_shift].v + f4_curr[i_pos + 2*i_N_shift - i_shift0].v);
				v_pos += v_N_shift;
				f4_volt[v_pos].v *= vv2[index].v;
				f4_volt[v_pos].v += vi2[index].v * (f4_curr[i_pos + i_N_shift].v - f4_curr[i_pos + i_N_shift - i_shift0].v - f4_curr[i_pos].v + f4_curr[i_pos - i_shift1].v);
			}
			const size_t i_pos_z_start = iRowOff;
			const size_t i_pos_z_end   = iRowOff + (nv-1)*i_z_stride;
			const unsigned int index = coeffs.index(x, y, 0);
#ifdef __SSE2__
			temp.v = (__m128)_mm_slli_si128((__m128i)f4_curr[i_pos_z_end + i_N_shift].v, 4);
#elif defined(__aarch64__) || defined(_M_ARM64)
			vst1q_f32(temp.f, vextq_f32(vdupq_n_f32(0.0f), vld1q_f32(f4_curr[i_pos_z_end + i_N_shift].f), 3));
#else
			temp.f[0] = 0; temp.f[1] = f4_curr[i_pos_z_end + i_N_shift].f[0]; temp.f[2] = f4_curr[i_pos_z_end + i_N_shift].f[1]; temp.f[3] = f4_curr[i_pos_z_end + i_N_shift].f[2];
#endif
			size_t v_pos = vRowOff;
			f4_volt[v_pos].v *= vv0[index].v;
			f4_volt[v_pos].v += vi0[index].v * (f4_curr[i_pos_z_start + i_N_shift*2].v - f4_curr[i_pos_z_start + i_N_shift*2 - i_shift1].v - f4_curr[i_pos_z_start + i_N_shift].v + temp.v);
#ifdef __SSE2__
			temp.v = (__m128)_mm_slli_si128((__m128i)f4_curr[i_pos_z_end].v, 4);
#elif defined(__aarch64__) || defined(_M_ARM64)
			vst1q_f32(temp.f, vextq_f32(vdupq_n_f32(0.0f), vld1q_f32(f4_curr[i_pos_z_end].f), 3));
#else
			temp.f[0] = 0; temp.f[1] = f4_curr[i_pos_z_end].f[0]; temp.f[2] = f4_curr[i_pos_z_end].f[1]; temp.f[3] = f4_curr[i_pos_z_end].f[2];
#endif
			v_pos += v_N_shift;
			f4_volt[v_pos].v *= vv1[index].v;
			f4_volt[v_pos].v += vi1[index].v * (f4_curr[i_pos_z_start].v - temp.v - f4_curr[i_pos_z_start + i_N_shift*2].v + f4_curr[i_pos_z_start + i_N_shift*2 - i_shift0].v);
			v_pos += v_N_shift;
			f4_volt[v_pos].v *= vv2[index].v;
			f4_volt[v_pos].v += vi2[index].v * (f4_curr[i_pos_z_start + i_N_shift].v - f4_curr[i_pos_z_start + i_N_shift - i_shift0].v - f4_curr[i_pos_z_start].v + f4_curr[i_pos_z_start - i_shift1].v);
		}
	}
}

void Engine_sse::UpdateCurrents(unsigned int startX, unsigned int numX)
{
	const f4vector* __restrict f4_volt = f4_volt_ptr->data();
	f4vector* __restrict f4_curr = f4_curr_ptr->data();
	const Coeffs_SSE_Compressed& coeffs = Op->GetCoeffsAs<Coeffs_SSE_Compressed>();

	const f4vector* __restrict ii0 = coeffs.f4_ii_Compressed[0].data();
	const f4vector* __restrict ii1 = coeffs.f4_ii_Compressed[1].data();
	const f4vector* __restrict ii2 = coeffs.f4_ii_Compressed[2].data();
	const f4vector* __restrict iv0 = coeffs.f4_iv_Compressed[0].data();
	const f4vector* __restrict iv1 = coeffs.f4_iv_Compressed[1].data();
	const f4vector* __restrict iv2 = coeffs.f4_iv_Compressed[2].data();

	const size_t v_N_shift = f4_volt_ptr->stride(0);
	const size_t i_N_shift = f4_curr_ptr->stride(0);
	const size_t v_x_stride = f4_volt_ptr->stride(1), v_y_stride = f4_volt_ptr->stride(2), v_z_stride = f4_volt_ptr->stride(3);
	const size_t i_x_stride = f4_curr_ptr->stride(1), i_y_stride = f4_curr_ptr->stride(2), i_z_stride = f4_curr_ptr->stride(3);
	const unsigned int ny = numLines[1], nv = numVectors;
	const bool unitZ = (v_z_stride==1 && i_z_stride==1 && coeffs.index.stride(2)==1);

	f4vector temp;
	for (unsigned int posX=0; posX<numX; ++posX)
	{
		const unsigned int x = startX + posX;
		for (unsigned int y=0; y<ny-1; ++y)
		{
			const size_t vRowOff = x*v_x_stride + y*v_y_stride;
			const size_t iRowOff = x*i_x_stride + y*i_y_stride;
			if (unitZ)
			{
				f4vector* __restrict c0 = f4_curr + iRowOff;
				f4vector* __restrict c1 = c0 + i_N_shift;
				f4vector* __restrict c2 = c1 + i_N_shift;
				const f4vector* __restrict v0 = f4_volt + vRowOff;
				const f4vector* __restrict v1 = v0 + v_N_shift;
				const f4vector* __restrict v2 = v1 + v_N_shift;
				const f4vector* __restrict v0_yp = v0 + v_y_stride;
				const f4vector* __restrict v2_yp = v2 + v_y_stride;
				const f4vector* __restrict v1_xp = v1 + v_x_stride;
				const f4vector* __restrict v2_xp = v2 + v_x_stride;
				const unsigned int* __restrict idxRow = &coeffs.index(x, y, 0);

				for (unsigned int z=0; z+1<nv; ++z)
				{
					const unsigned int idx = idxRow[z];
					c0[z].v *= ii0[idx].v;
					c0[z].v += iv0[idx].v * (v2[z].v - v2_yp[z].v - v1[z].v + v1[z+1].v);
					c1[z].v *= ii1[idx].v;
					c1[z].v += iv1[idx].v * (v0[z].v - v0[z+1].v - v2[z].v + v2_xp[z].v);
					c2[z].v *= ii2[idx].v;
					c2[z].v += iv2[idx].v * (v1[z].v - v1_xp[z].v - v0[z].v + v0_yp[z].v);
				}

				const unsigned int zEnd = nv - 1;
				const unsigned int idxE = idxRow[zEnd];
#ifdef __SSE2__
				temp.v = (__m128)_mm_srli_si128((__m128i)v1[0].v, 4);
#elif defined(__aarch64__) || defined(_M_ARM64)
				vst1q_f32(temp.f, vextq_f32(vld1q_f32(v1[0].f), vdupq_n_f32(0.0f), 1));
#else
				temp.f[0] = v1[0].f[1]; temp.f[1] = v1[0].f[2]; temp.f[2] = v1[0].f[3]; temp.f[3] = 0;
#endif
				c0[zEnd].v *= ii0[idxE].v;
				c0[zEnd].v += iv0[idxE].v * (v2[zEnd].v - v2_yp[zEnd].v - v1[zEnd].v + temp.v);

#ifdef __SSE2__
				temp.v = (__m128)_mm_srli_si128((__m128i)v0[0].v, 4);
#elif defined(__aarch64__) || defined(_M_ARM64)
				vst1q_f32(temp.f, vextq_f32(vld1q_f32(v0[0].f), vdupq_n_f32(0.0f), 1));
#else
				temp.f[0] = v0[0].f[1]; temp.f[1] = v0[0].f[2]; temp.f[2] = v0[0].f[3]; temp.f[3] = 0;
#endif
				c1[zEnd].v *= ii1[idxE].v;
				c1[zEnd].v += iv1[idxE].v * (v0[zEnd].v - temp.v - v2[zEnd].v + v2_xp[zEnd].v);

				c2[zEnd].v *= ii2[idxE].v;
				c2[zEnd].v += iv2[idxE].v * (v1[zEnd].v - v1_xp[zEnd].v - v0[zEnd].v + v0_yp[zEnd].v);
				continue;
			}
			for (unsigned int z=0; z+1<nv; ++z)
			{
				const unsigned int index = coeffs.index(x, y, z);
				size_t i_pos = iRowOff + z*i_z_stride;
				const size_t v_pos = vRowOff + z*v_z_stride;
				f4_curr[i_pos].v *= ii0[index].v;
				f4_curr[i_pos].v += iv0[index].v * (f4_volt[v_pos + 2*v_N_shift].v - f4_volt[v_pos + 2*v_N_shift + v_y_stride].v - f4_volt[v_pos + v_N_shift].v + f4_volt[v_pos + v_N_shift + v_z_stride].v);
				i_pos += i_N_shift;
				f4_curr[i_pos].v *= ii1[index].v;
				f4_curr[i_pos].v += iv1[index].v * (f4_volt[v_pos].v - f4_volt[v_pos + v_z_stride].v - f4_volt[v_pos + 2*v_N_shift].v + f4_volt[v_pos + 2*v_N_shift + v_x_stride].v);
				i_pos += i_N_shift;
				f4_curr[i_pos].v *= ii2[index].v;
				f4_curr[i_pos].v += iv2[index].v * (f4_volt[v_pos + v_N_shift].v - f4_volt[v_pos + v_N_shift + v_x_stride].v - f4_volt[v_pos].v + f4_volt[v_pos + v_y_stride].v);
			}
			const size_t v_pos_z_start = vRowOff;
			const size_t v_pos_z_end   = vRowOff + (nv-1)*v_z_stride;
			const unsigned int index = coeffs.index(x, y, nv-1);
#ifdef __SSE2__
			temp.v = (__m128)_mm_srli_si128((__m128i)f4_volt[v_pos_z_start + v_N_shift].v, 4);
#elif defined(__aarch64__) || defined(_M_ARM64)
			vst1q_f32(temp.f, vextq_f32(vld1q_f32(f4_volt[v_pos_z_start + v_N_shift].f), vdupq_n_f32(0.0f), 1));
#else
			temp.f[0] = f4_volt[v_pos_z_start + v_N_shift].f[1]; temp.f[1] = f4_volt[v_pos_z_start + v_N_shift].f[2]; temp.f[2] = f4_volt[v_pos_z_start + v_N_shift].f[3]; temp.f[3] = 0;
#endif
			size_t i_pos = iRowOff + (nv-1)*i_z_stride;
			f4_curr[i_pos].v *= ii0[index].v;
			f4_curr[i_pos].v += iv0[index].v * (f4_volt[v_pos_z_end + 2*v_N_shift].v - f4_volt[v_pos_z_end + 2*v_N_shift + v_y_stride].v - f4_volt[v_pos_z_end + v_N_shift].v + temp.v);
#ifdef __SSE2__
			temp.v = (__m128)_mm_srli_si128((__m128i)f4_volt[v_pos_z_start].v, 4);
#elif defined(__aarch64__) || defined(_M_ARM64)
			vst1q_f32(temp.f, vextq_f32(vld1q_f32(f4_volt[v_pos_z_start].f), vdupq_n_f32(0.0f), 1));
#else
			temp.f[0] = f4_volt[v_pos_z_start].f[1]; temp.f[1] = f4_volt[v_pos_z_start].f[2]; temp.f[2] = f4_volt[v_pos_z_start].f[3]; temp.f[3] = 0;
#endif
			i_pos += i_N_shift;
			f4_curr[i_pos].v *= ii1[index].v;
			f4_curr[i_pos].v += iv1[index].v * (f4_volt[v_pos_z_end].v - temp.v - f4_volt[v_pos_z_end + 2*v_N_shift].v + f4_volt[v_pos_z_end + 2*v_N_shift + v_x_stride].v);
			i_pos += i_N_shift;
			f4_curr[i_pos].v *= ii2[index].v;
			f4_curr[i_pos].v += iv2[index].v * (f4_volt[v_pos_z_end + v_N_shift].v - f4_volt[v_pos_z_end + v_N_shift + v_x_stride].v - f4_volt[v_pos_z_end].v + f4_volt[v_pos_z_end + v_y_stride].v);
		}
	}
}
