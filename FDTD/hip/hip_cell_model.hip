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

// The main updates on the cell model (GPU_Backend::Init()): the per-node body of
// FDTD/kernels/cell_update.h, one thread per node.

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "hip_internal.h"
#include "FDTD/gpu_cell_model.h"
#include "tools/global.h"
#include "FDTD/engine_plan.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <future>
#include <map>
#include <thread>
#include <tuple>

//! Run \a work(begin, end) for the parts of [0, n) on a few threads
template <typename Work>
static void HIP_Parallel(size_t n, Work work)
{
	const size_t threads = (n<(1u<<18)) ? 1 : std::min(std::max(std::thread::hardware_concurrency(), 1u), 8u);
	std::vector<std::future<void>> workers;
	for (size_t t=1; t<threads; ++t)
		workers.push_back(std::async(std::launch::async, [=]() {work(n*t/threads, n*(t+1)/threads);}));
	work(0, n/threads);
	for (std::future<void>& w : workers)
		w.get();
}

template <typename Index, typename A>
__global__ void cm_voltages(float* __restrict__ V, const float* __restrict__ I, const Index* __restrict__ index, CM_Field F, HIP_GridDim N, CM_Box b)
{
	const unsigned int z = b.z0 + blockIdx.x*blockDim.x + threadIdx.x;
	const unsigned int y = b.y0 + blockIdx.y*blockDim.y + threadIdx.y;
	const unsigned int x = b.x0 + blockIdx.z;
	if ((z>=b.z1) || (y>=b.y1))
		return;
	cm_update_voltages<Index, A>(V, I, index, F, N.nx, N.ny, N.nz, x, y, z);
}

template <typename Index, typename A>
__global__ void cm_currents(float* __restrict__ I, const float* __restrict__ V, const Index* __restrict__ index, CM_Field F, HIP_GridDim N, CM_Box b)
{
	const unsigned int z = b.z0 + blockIdx.x*blockDim.x + threadIdx.x;
	const unsigned int y = b.y0 + blockIdx.y*blockDim.y + threadIdx.y;
	// Map low block indices to the last voltage planes for L2 reuse on a
	// flat sweep. Keep the order within tiles and split launches.
#if defined(OPENEMS_HIP_AS_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
	const unsigned int x = (b.x0==0 && b.x1==N.nx) ? b.x1-1-blockIdx.z : b.x0 + blockIdx.z;
#else
	const unsigned int x = b.x0 + blockIdx.z;
#endif
	if ((z>=b.z1) || (y>=b.y1))
		return;
	cm_update_currents<Index, A>(I, V, index, F, N.nx, N.ny, N.nz, x, y, z);
}

#ifdef OPENEMS_HIP_AS_CUDA
// The main updates on CM_Packed: the operations of cm_apply_component() in the same order, so bit-identical results

__device__ __forceinline__ float cmp_upml(const float4& c, float a, float gf, float curl, float x, float* __restrict__ state)
{
	const float fl = *state;
	const float Fn = c.x*fl + a*gf*curl;
	*state = Fn;
	return c.y*x - c.z*fl + c.w*Fn;
}

//! ZERO, LOSSLESS (\a vv 1) and LOSSY without a branch: nearly every warp holds a cell at a metal wall; \a mask 0 for ZERO, else all bits
__device__ __forceinline__ float cmp_stateless(float vv, uint32_t mask, float a, float gf, float curl, float x)
{
	return __uint_as_float(mask & __float_as_uint(vv*x + a*gf*curl));
}

//! Update node \a i (line z) of field \a X from its curls, \a line the index of its (x, y)
template <typename A>
__device__ __forceinline__ void cmp_update(float* __restrict__ X, const float4& head, uint32_t flags, const CM_Packed& P, const CM_Field& F, unsigned int idx,
                                           A i, A sN, A line, unsigned int z, float c0, float c1, float c2)
{
	const float4 gxy = P.gxy[line], gz = P.gz[z];
	const float a0 = head.x*gxy.x, a1 = head.y*gxy.y, a2 = head.z*gxy.z;
	const float x0 = X[i], x1 = X[sN+i], x2 = X[2*sN+i];
	float y0, y1, y2;
	if (flags & CMP_UPML3)
	{
		const uint4 ln = P.line[line];
		const A slot = (A)(ln.x + z - ((z>=ln.y) ? ln.z : 0)), ns = (A)F.numSlots;
		const int4 base = P.base[idx];
		const int p0 = base.x + ((flags & CMP_PROFILE) ? (int)z : 0);
		const int p1 = base.y + ((flags & (CMP_PROFILE<<1)) ? (int)z : 0);
		const int p2 = base.z + ((flags & (CMP_PROFILE<<2)) ? (int)z : 0);
		const float4 k0 = P.coef[p0], k1 = P.coef[p1], k2 = P.coef[p2];
		const float m0 = P.coef_m[p0], m1 = P.coef_m[p1], m2 = P.coef_m[p2];
		y0 = cmp_upml(k0, a0*m0, gz.x, c0, x0, F.state + slot);
		y1 = cmp_upml(k1, a1*m1, gz.y, c1, x1, F.state + ns + slot);
		y2 = cmp_upml(k2, a2*m2, gz.z, c2, x2, F.state + 2*ns + slot);
	}
	else
	{
		const float4 vv = P.vv[idx];
		const uint32_t zero = __float_as_uint(vv.w);
		y0 = cmp_stateless(vv.x, (zero & 1) - 1, a0, gz.x, c0, x0);
		y1 = cmp_stateless(vv.y, ((zero>>1) & 1) - 1, a1, gz.y, c1, x1);
		y2 = cmp_stateless(vv.z, ((zero>>2) & 1) - 1, a2, gz.z, c2, x2);
	}
	X[i] = y0;
	X[sN+i] = y1;
	X[2*sN+i] = y2;
}

//! As cm_voltages(); \a General: CM_Packed::general
template <typename Index, typename A, bool General>
__global__ void cmp_voltages(float* __restrict__ V, const float* __restrict__ I, const Index* __restrict__ index, CM_Field F, CM_Packed P, HIP_GridDim N, CM_Box b)
{
	const unsigned int z = b.z0 + blockIdx.x*blockDim.x + threadIdx.x;
	const unsigned int y = b.y0 + blockIdx.y*blockDim.y + threadIdx.y;
	const unsigned int x = b.x0 + blockIdx.z;
	if ((z>=b.z1) || (y>=b.y1))
		return;
	const A sy = N.nz, sx = (A)N.ny*N.nz, sN = (A)N.nx*sx, line = (A)x*N.ny + y, i = line*N.nz + z;
	const unsigned int idx = index[i];
	const float4 head = P.head[idx];
	const uint32_t flags = __float_as_uint(head.w);
	if (General && !(flags & (CMP_STATELESS | CMP_UPML3)))
	{
		cm_update_voltages<Index, A>(V, I, index, F, N.nx, N.ny, N.nz, x, y, z);
		return;
	}
	const A dx = (x>0) ? sx : 0, dy = (y>0) ? sy : 0, dz = (z>0) ? 1 : 0;
	const float *Ix = I, *Iy = I + sN, *Iz = I + 2*sN;
	const float c0 = Iz[i] - Iz[i-dy] - Iy[i] + Iy[i-dz];
	const float c1 = Ix[i] - Ix[i-dz] - Iz[i] + Iz[i-dx];
	const float c2 = Iy[i] - Iy[i-dx] - Ix[i] + Ix[i-dy];
	cmp_update<A>(V, head, flags, P, F, idx, i, sN, line, z, c0, c1, c2);
}

template <typename Index, typename A, bool General>
__global__ void cmp_currents(float* __restrict__ I, const float* __restrict__ V, const Index* __restrict__ index, CM_Field F, CM_Packed P, HIP_GridDim N, CM_Box b)
{
	const unsigned int z = b.z0 + blockIdx.x*blockDim.x + threadIdx.x;
	const unsigned int y = b.y0 + blockIdx.y*blockDim.y + threadIdx.y;
	const unsigned int x = (b.x0==0 && b.x1==N.nx) ? b.x1-1-blockIdx.z : b.x0 + blockIdx.z;   // as cm_currents()
	if ((z>=b.z1) || (y>=b.y1))
		return;
	const A sy = N.nz, sx = (A)N.ny*N.nz, sN = (A)N.nx*sx, line = (A)x*N.ny + y, i = line*N.nz + z;
	const unsigned int idx = index[i];
	const float4 head = P.head[idx];
	const uint32_t flags = __float_as_uint(head.w);
	if (General && !(flags & (CMP_STATELESS | CMP_UPML3)))
	{
		cm_update_currents<Index, A>(I, V, index, F, N.nx, N.ny, N.nz, x, y, z);
		return;
	}
	if ((x+1==N.nx) || (y+1==N.ny) || (z+1==N.nz))
		return;   // CM_SKIP: no neighbour to read
	const float *Vx = V, *Vy = V + sN, *Vz = V + 2*sN;
	const float c0 = Vz[i] - Vz[i+sy] - Vy[i] + Vy[i+1];
	const float c1 = Vx[i] - Vx[i+1] - Vz[i] + Vz[i+sx];
	const float c2 = Vy[i] - Vy[i+sx] - Vx[i] + Vx[i+sy];
	cmp_update<A>(I, head, flags, P, F, idx, i, sN, line, z, c0, c1, c2);
}

//! The state slots of the CMP_UPML3 nodes of each line along z for CM_Packed::line, \a upml per combination: whether its nodes are.
//! false: a line whose slots jump more than once
static bool PackSlots(const GPU_CellModel::Field& src, unsigned int nz, const std::vector<uint8_t>& upml, std::vector<uint4>& line)
{
	std::atomic<bool> good(true);
	HIP_Parallel(line.size(), [&](size_t begin, size_t end) {
		for (size_t l=begin; l<end && good; ++l)
		{
			const uint32_t* slot = src.slot.data() + l*nz;
			const uint32_t* index = src.index.data() + l*nz;
			uint4 ln = make_uint4(0, nz, 0, 0);
			bool first = true;
			for (unsigned int z=0; z<nz; ++z)
			{
				if ((slot[z]==UINT32_MAX) || !upml[index[z]])
					continue;
				if (first)
					ln.x = slot[z] - z;   // modulo 2^32
				first = false;
				if ((slot[z]!=ln.x + z - ln.z) && (ln.z==0))
				{
					ln.y = z;
					ln.z = ln.x + z - slot[z];
				}
				if (slot[z]!=ln.x + z - ln.z)
					good = false;
			}
			line[l] = ln;
		}
	});
	return good;
}

//! Fill CM_Packed of field \a f; false: the model does not fit it
static bool PackModel(GPU_Backend_HIP::Impl* d, int f, const GPU_CellModel::Field& src)
{
	const unsigned int nz = d->dim.nz;
	const size_t lines = (size_t)d->dim.nx*d->dim.ny;
	std::vector<float4> coef(src.profile[1].size());
	std::vector<float> coef_m(src.profile[0]);
	for (size_t p=0; p<coef.size(); ++p)
		coef[p] = make_float4(src.profile[1][p], src.profile[2][p], src.profile[3][p], src.profile[4][p]);
	CM_Packed& P = d->cm_packed[f];
	P.general = false;
	std::map<std::tuple<float, float, float, float>, int> constants;
	std::vector<float4> head, vv;
	std::vector<int4> base;
	std::vector<uint8_t> upml3;
	for (const CM_Combo& cb : src.combos)
	{
		uint32_t flags = 0, zero = 0;
		bool upml = true, stateless = true;
		for (int n=0; n<3; ++n)
		{
			// the kernels leave out the last lines, the only currents CM_SKIP
			stateless = stateless && ((cb.cls[n]<=CM_LOSSY) || ((f==1) && (cb.cls[n]==CM_SKIP)));
			zero |= (uint32_t)(cb.cls[n]==CM_ZERO)<<n;
			upml = upml && ((cb.cls[n]==CM_UPML) || (cb.cls[n]==CM_UPML_PROFILE)) && (cb.c[n].state==n);
		}
		int b[3] = {0, 0, 0};
		for (int n=0; n<3 && upml; ++n)
		{
			flags |= CMP_UPML3;
			if (cb.cls[n]==CM_UPML_PROFILE)
			{
				b[n] = cb.c[n].p0;
				flags |= CMP_PROFILE<<n;
				continue;
			}
			const auto it = constants.emplace(std::make_tuple(cb.vv[n], cb.c[n].uvv, cb.c[n].ufo, cb.c[n].ufn), (int)coef.size());
			b[n] = it.first->second;
			if (it.second)
			{
				coef.push_back(make_float4(cb.vv[n], cb.c[n].uvv, cb.c[n].ufo, cb.c[n].ufn));
				coef_m.push_back(1);
			}
		}
		if (stateless)
			flags = CMP_STATELESS;
		if (!upml && !stateless)
			P.general = true;
		upml3.push_back(upml);
		auto bits = [](uint32_t u) {float v; memcpy(&v, &u, sizeof(v)); return v;};
		auto loss = [&cb](int n) {return (cb.cls[n]==CM_LOSSLESS) ? 1.0f : cb.vv[n];};
		head.push_back(make_float4(cb.m[0], cb.m[1], cb.m[2], bits(flags)));
		vv.push_back(make_float4(loss(0), loss(1), loss(2), bits(zero)));
		base.push_back(make_int4(b[0], b[1], b[2], 0));
	}
	if (coef.size()>INT32_MAX)
		return false;
	std::vector<uint4> line(lines, make_uint4(0, nz, 0, 0));
	if ((src.numSlots>0) && !PackSlots(src, nz, upml3, line))
		return false;
	std::vector<float4> gxy(lines), gz(nz);
	for (size_t l=0; l<lines; ++l)
		gxy[l] = make_float4(src.gxy[0][l], src.gxy[1][l], src.gxy[2][l], 0);
	for (unsigned int z=0; z<nz; ++z)
		gz[z] = make_float4(src.gz[0][z], src.gz[1][z], src.gz[2][z], 0);
	P.head = d->AllocAsync<float4>(head.size(), head.data());
	P.vv = d->AllocAsync<float4>(vv.size(), vv.data());
	P.base = d->AllocAsync<int4>(base.size(), base.data());
	P.coef = d->AllocAsync<float4>(coef.size(), coef.data());
	P.coef_m = d->AllocAsync<float>(coef_m.size(), coef_m.data());
	P.gxy = d->AllocAsync<float4>(gxy.size(), gxy.data());
	P.gz = d->AllocAsync<float4>(gz.size(), gz.data());
	P.line = d->AllocAsync<uint4>(line.size(), line.data());
	d->Flush();   // the host arrays end here
	return true;
}
#endif

// The fused step (GPU_Backend::PrepareFused()): the voltages and currents of a timestep in one pass, from the fields
// into the second buffers, swapped after it (the step reads only old values, so the tiles need no order). A block of
// TZ x TY threads walks through the XC lines of its chunk along x: the new voltages of line x+1, then the currents of
// line x from the new voltages of x (shared memory) and x+1 (registers). It owns (TZ-1) x (TY-1) nodes; its last
// thread along z and y computes the voltages next to them, and every thread those of the line after the chunk, which
// the neighbouring tiles own: the same values, without storing the state (cm_apply_component()). The new state of the
// voltages goes to a second buffer too: the neighbouring tiles read the old one. Only the owner computes a current, its
// state stays in place. The late currents are left for SeamUpdate(), after the hooks between the two updates.

//! Whether the current of node \a i waits for SeamUpdate()
__device__ __forceinline__ bool cm_is_late(const uint32_t* late, uint64_t i)
{
	return late && ((late[i>>5]>>(i&31)) & 1u);
}

//! The currents of node \a i at (x, y, z) from \a Iin into \a Iout, as cm_update_currents(), from the new voltages in shared
//! memory at \a s (component stride \a sc, the next node along y at +TZ, along z at +1) and of the next node along x, \a vx1 and
//! \a vx2 (the curls read no x component there).
//! The components written out, a constant n each: no array indexed at run time (local memory on a device)
template <typename Index, typename A>
__device__ __forceinline__ void cm_fused_currents(const float* __restrict__ Iin, float* __restrict__ Iout, const Index* __restrict__ index, const CM_Field& F,
                                                  const HIP_GridDim& N, unsigned int x, unsigned int y, unsigned int z, A i, A sN,
                                                  const float* s, unsigned int sc, unsigned int TZ, float vx1, float vx2)
{
	const float o0 = s[0], o1 = s[sc], o2 = s[2*sc];
	const float c0 = o2 - s[2*sc + TZ] - o1 + s[sc + 1];
	const float c1 = o0 - s[1] - o2 + vx2;
	const float c2 = o1 - vx1 - o0 + s[TZ];
	const CM_Combo& cb = F.combos[index[i]];
	const A line = (A)x*N.ny + y;
	if (cb.state & CM_LOSSLESS3)
	{
		const float a0 = CM_FACTOR(cb, F, 0, line), a1 = CM_FACTOR(cb, F, 1, line), a2 = CM_FACTOR(cb, F, 2, line);
		Iout[i]      = Iin[i]      + a0*F.gz[0][z]*c0;
		Iout[sN+i]   = Iin[sN+i]   + a1*F.gz[1][z]*c1;
		Iout[2*sN+i] = Iin[2*sN+i] + a2*F.gz[2][z]*c2;
		return;
	}
	const uint32_t slot = (cb.state & CM_STATE) ? F.slot[i] : 0;
	Iout[i]      = cm_component_value(cb, F, 0, line, z, Iin[i], c0, slot, true, F.state);
	Iout[sN+i]   = cm_component_value(cb, F, 1, line, z, Iin[sN+i], c1, slot, true, F.state);
	Iout[2*sN+i] = cm_component_value(cb, F, 2, line, z, Iin[2*sN+i], c2, slot, true, F.state);
}

template <typename Index, typename A>
__global__ void __launch_bounds__(512) cm_fused(const float* __restrict__ Vin, const float* __restrict__ Iin, float* __restrict__ Vout, float* __restrict__ Iout,
                                                const Index* __restrict__ iv, const Index* __restrict__ ii, CM_Field FV, CM_Field FI, HIP_GridDim N,
                                                unsigned int XC, const uint32_t* __restrict__ late, float* __restrict__ vstate)
{
	extern __shared__ float sV[];   // [3][TY][TZ]: the new voltages of line x
	const unsigned int TZ = blockDim.x, TY = blockDim.y, tz = threadIdx.x, ty = threadIdx.y;
	const unsigned int z = blockIdx.x*(TZ-1) + tz, y = blockIdx.y*(TY-1) + ty;
	const unsigned int xs = blockIdx.z*XC, xe = min(xs+XC, N.nx);
	const bool in_grid = (z<N.nz) && (y<N.ny);
	const bool owner = in_grid && (tz+1<TZ) && (ty+1<TY);
	const A sy = N.nz, sx = (A)N.ny*N.nz, sN = (A)N.nx*sx;
	const unsigned int sc = TY*TZ;
	float* s = sV + ty*TZ + tz;
	// the new voltages of line x, stored if owned
	auto volt = [&](unsigned int x, float& v0, float& v1, float& v2) {
		v0 = v1 = v2 = 0;
		if (in_grid && (x<N.nx))
		{
			const bool own = owner && (x<xe);
			cm_voltage_values<Index, A>(Vin, Iin, iv, FV, N.nx, N.ny, N.nz, x, y, z, v0, v1, v2, own, vstate);
			if (own)
			{
				const A i = x*sx + y*sy + z;
				Vout[i] = v0;
				Vout[sN+i] = v1;
				Vout[2*sN+i] = v2;
			}
		}
	};
	float v0, v1, v2;
	volt(xs, v0, v1, v2);
	s[0] = v0;
	s[sc] = v1;
	s[2*sc] = v2;
	__syncthreads();
	for (unsigned int x=xs; x<xe; ++x)
	{
		volt(x+1, v0, v1, v2);
		if (owner)
		{
			const A i = x*sx + y*sy + z;
			if (!cm_is_late(late, i))
				cm_fused_currents<Index, A>(Iin, Iout, ii, FI, N, x, y, z, i, sN, s, sc, TZ, v1, v2);
		}
		__syncthreads();
		s[0] = v0;
		s[sc] = v1;
		s[2*sc] = v2;
		__syncthreads();
	}
}

//! The late currents, after the hooks: in place in the old currents \a I, from the new voltages, then copied to \a Iout
template <typename Index>
__global__ void cm_late_currents(float* __restrict__ I, float* __restrict__ Iout, const float* __restrict__ V, const Index* __restrict__ index, CM_Field F,
                                 HIP_GridDim N, const uint64_t* __restrict__ list, uint64_t count)
{
	const uint64_t n = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x;
	if (n>=count)
		return;
	const uint64_t i = list[n], sN = (uint64_t)N.nx*N.ny*N.nz;
	const unsigned int z = i%N.nz, y = (i/N.nz)%N.ny, x = i/((uint64_t)N.nz*N.ny);
	cm_update_currents<Index>(I, V, index, F, N.nx, N.ny, N.nz, x, y, z);
	Iout[i] = I[i];
	Iout[sN+i] = I[sN+i];
	Iout[2*sN+i] = I[2*sN+i];
}

bool GPU_Backend_HIP::Init(const Operator* op, const GPU_CellModel& m)
{
	if (!InitFields(op))
		return false;
	if ((m.numLines[0]!=d->dim.nx) || (m.numLines[1]!=d->dim.ny) || (m.numLines[2]!=d->dim.nz))
		return false;
	d->cm_index16 = m.Index16();
	size_t bytes = 0;
	std::unique_ptr<uint16_t[]> index16[2];   // until the uploads are done
	for (int f=0; f<2; ++f)
	{
		const GPU_CellModel::Field& src = m.field[f];
		CM_Field& F = d->cm_field[f];
		if (d->cm_index16)
		{
			const size_t n = src.index.size();
			index16[f].reset(new uint16_t[n]);
			uint16_t* to = index16[f].get();
			const uint32_t* from = src.index.data();
			HIP_Parallel(n, [=](size_t begin, size_t end) {std::copy(from+begin, from+end, to+begin);});
			d->cm_index[f] = d->AllocAsync<uint16_t>(n, to);
			bytes += n*2;
		}
		else
		{
			d->cm_index[f] = d->AllocAsync<uint32_t>(src.index.size(), src.index.data());
			bytes += src.index.size()*4;
		}
		F.combos = d->AllocAsync<CM_Combo>(src.combos.size(), src.combos.data());
		F.slot = d->AllocAsync<uint32_t>(src.slot.size(), src.slot.data());
		F.numSlots = src.numSlots;
		F.state = d->AllocAsync<float>(src.numSlots*src.slotFloats);   // zero
		d->cm_state_size[f] = src.numSlots*src.slotFloats;
		F.poles = d->AllocAsync<CM_Pole>(src.poles.size(), src.poles.data());
		for (int q=0; q<5; ++q)
			F.profile[q] = d->AllocAsync<float>(src.profile[q].size(), src.profile[q].data());
		for (int n=0; n<3; ++n)
		{
			F.gxy[n] = d->AllocAsync<float>(src.gxy[n].size(), src.gxy[n].data());
			F.gz[n] = d->AllocAsync<float>(src.gz[n].size(), src.gz[n].data());
		}
		bytes += src.combos.size()*sizeof(CM_Combo) + src.slot.size()*4 + src.numSlots*src.slotFloats*4;
		if (g_settings.GetVerboseLevel()>0)
			std::cout << "GPU_Backend_HIP: cell model, " << (f ? "currents" : "voltages") << ": " << src.combos.size() << " combinations, "
			          << src.numSlots << " state slots of " << src.slotFloats << " floats, " << src.poles.size() << " poles" << std::endl;
	}
	d->Flush();
#ifdef OPENEMS_HIP_AS_CUDA
	const char* env = getenv("OPENEMS_HIP_PACKED");   // 0: the general kernels
	d->cm_use_packed = !(env && (std::string(env)=="0")) && PackModel(d, 0, m.field[0]) && PackModel(d, 1, m.field[1]);
#endif
	if (g_settings.GetVerboseLevel()>0)
		std::cout << "GPU_Backend_HIP: cell model on the device, " << bytes/1048576 << " MiB, " << (d->cm_index16 ? 16 : 32) << " bit node index" << std::endl;
	return true;
}

//! The main voltage or current update of the nodes of \a box
template <typename Index, typename A>
static void HIP_LaunchUpdate(GPU_Backend_HIP::Impl* d, bool voltages, const Engine_Box& box)
{
	const HIP_GridDim N = d->dim;
	CM_Box all;
	if (!GPU_UpdateBox(box, N.nx, N.ny, N.nz, all))
		return;
	const unsigned int nz = all.z1-all.z0, ny = all.y1-all.y0;
	// a block per x line: in launches of at most max_grid_z lines, each from its first line b.x0
	for (unsigned int xa=all.x0; xa<all.x1; xa=(unsigned int)std::min<uint64_t>(all.x1, (uint64_t)xa + d->max_grid_z))
	{
		const unsigned int n = (unsigned int)std::min<uint64_t>(all.x1-xa, d->max_grid_z);
		CM_Box b = all;
		b.x0 = xa;
		b.x1 = xa+n;
#ifdef OPENEMS_HIP_AS_CUDA
		if (d->cm_use_packed)
		{
			const CM_Packed& P = d->cm_packed[voltages ? 0 : 1];
			if (voltages)
				HIP_Launch(d, "cmp_voltages", P.general ? cmp_voltages<Index, A, true> : cmp_voltages<Index, A, false>, nz, ny, n,
				           d->volt, (const float*)d->curr, (const Index*)d->cm_index[0], d->cm_field[0], P, N, b);
			else
				HIP_Launch(d, "cmp_currents", P.general ? cmp_currents<Index, A, true> : cmp_currents<Index, A, false>, nz, ny, n,
				           d->curr, (const float*)d->volt, (const Index*)d->cm_index[1], d->cm_field[1], P, N, b);
			continue;
		}
#endif
		if (voltages)
			HIP_Launch(d, "cm_voltages", cm_voltages<Index, A>, nz, ny, n, d->volt, (const float*)d->curr, (const Index*)d->cm_index[0], d->cm_field[0], N, b);
		else
			HIP_Launch(d, "cm_currents", cm_currents<Index, A>, nz, ny, n, d->curr, (const float*)d->volt, (const Index*)d->cm_index[1], d->cm_field[1], N, b);
	}
}

static void HIP_CM_Update(GPU_Backend_HIP::Impl* d, bool voltages, const Engine_Box& box)
{
	const bool a32 = GPU_FieldIndex32(d->numCells);
	if (d->cm_index16)
		a32 ? HIP_LaunchUpdate<uint16_t, uint32_t>(d, voltages, box) : HIP_LaunchUpdate<uint16_t, uint64_t>(d, voltages, box);
	else
		a32 ? HIP_LaunchUpdate<uint32_t, uint32_t>(d, voltages, box) : HIP_LaunchUpdate<uint32_t, uint64_t>(d, voltages, box);
}

void GPU_Backend_HIP::UpdateVoltages(const Engine_Box& box)
{
	HIP_CM_Update(d, true, box);
}

void GPU_Backend_HIP::UpdateCurrents(const Engine_Box& box)
{
	HIP_CM_Update(d, false, box);
}

bool GPU_Backend_HIP::PrepareFused(const std::vector<uint64_t>& late)
{
	Impl::Fused& f = d->fused;
	ReleaseFused();
	// as the fused step before the cell model had it: a wavefront along z, 8 rows, short chunks (8 lines: +3 %
	// over 4 on an RTX 3060)
	f.TZ = 32;
	f.TY = 8;
	f.XC = 8;
	if (const char* env = getenv("OPENEMS_HIP_FUSED"))   // TZ:TY:XC, for measurements
	{
		unsigned int v[3] = {0, 0, 0};
		if ((sscanf(env, "%u:%u:%u", &v[0], &v[1], &v[2])!=3) || (v[0]<2) || (v[1]<2) || (v[0]*v[1]>512) || (v[2]<1))
			throw std::invalid_argument("GPU_Backend_HIP: OPENEMS_HIP_FUSED must be TZ:TY:XC, TZ and TY at least 2, TZ*TY at most 512");
		f.TZ = v[0];
		f.TY = v[1];
		f.XC = v[2];
	}
	// one launch: a block per chunk of XC lines along x
	if ((d->dim.nx + f.XC - 1)/f.XC > d->max_grid_z)
	{
		if (g_settings.GetVerboseLevel()>0)
			std::cout << "GPU_Backend_HIP: no fused step: more chunks of " << f.XC << " x lines than a launch allows" << std::endl;
		return false;
	}
	// the second buffers: only a speed-up, without the memory the main updates stay separate. They
	// leave some memory free (256 MiB or 5 %), for what is allocated later (energy sums, snapshots)
	const size_t need = (2*3*d->numCells + d->cm_state_size[0])*sizeof(float) + (late.empty() ? 0 : d->numCells/8 + 8*late.size());
	size_t free_bytes = 0, total_bytes = 0;
	if ((hipMemGetInfo(&free_bytes, &total_bytes)==hipSuccess)
	    && (free_bytes < need + std::max<size_t>((size_t)256 << 20, total_bytes/20)))
	{
		if (g_settings.GetVerboseLevel()>0)
			std::cout << "GPU_Backend_HIP: no fused step: " << need/1048576 << " MiB for the second field buffers, "
			          << free_bytes/1048576 << " MiB free" << std::endl;
		return false;
	}
	(void)hipGetLastError();
	f.volt = d->TryAlloc<float>(3*d->numCells);
	f.curr = f.volt ? d->TryAlloc<float>(3*d->numCells) : NULL;
	f.vstate = f.curr ? d->TryAlloc<float>(std::max<size_t>(d->cm_state_size[0], 1)) : NULL;
	if (f.vstate==NULL)
	{
		ReleaseFused();
		if (g_settings.GetVerboseLevel()>0)
			std::cout << "GPU_Backend_HIP: no fused step: not enough device memory for the second field buffers" << std::endl;
		return false;
	}
	if (!late.empty())
	{
		std::vector<uint32_t> bits((d->numCells + 31)/32, 0);
		for (uint64_t n : late)
			bits[n>>5] |= 1u<<(n&31);
		f.late = d->Alloc<uint32_t>(bits.size(), bits.data());
		f.list = d->Alloc<uint64_t>(late.size(), late.data());
		f.count = late.size();
	}
	if (g_settings.GetVerboseLevel()>0)
		std::cout << "GPU_Backend_HIP: fused step, tiles of " << f.TZ-1 << "x" << f.TY-1 << " nodes (z, y), chunks of " << f.XC << " lines along x, "
		          << (2*3*d->numCells + d->cm_state_size[0])*sizeof(float)/1048576 << " MiB for the second field buffers" << std::endl;
	return true;
}

void GPU_Backend_HIP::ReleaseFused()
{
#ifdef OPENEMS_HIP_AS_CUDA
	DiscardBlock();
#endif
	Impl::Fused& f = d->fused;
	d->Free(f.volt);
	d->Free(f.curr);
	d->Free(f.vstate);
	d->Free(f.late);
	d->Free(f.list);
	f.volt = f.curr = f.vstate = NULL;
	f.late = NULL;
	f.list = NULL;
	f.count = 0;
}

template <typename Index, typename A>
static void HIP_LaunchFused(GPU_Backend_HIP::Impl* d)
{
	const GPU_Backend_HIP::Impl::Fused& f = d->fused;
	const HIP_GridDim N = d->dim;
	const dim3 block(f.TZ, f.TY, 1);
	const dim3 grid((N.nz + f.TZ - 2)/(f.TZ - 1), (N.ny + f.TY - 2)/(f.TY - 1), (N.nx + f.XC - 1)/f.XC);
	cm_fused<Index, A><<<grid, block, 3*f.TY*f.TZ*sizeof(float), d->Stream()>>>(d->volt, d->curr, f.volt, f.curr, (const Index*)d->cm_index[0],
	                                                                      (const Index*)d->cm_index[1], d->cm_field[0], d->cm_field[1], N, f.XC, f.late, f.vstate);
}

void GPU_Backend_HIP::FusedUpdate()
{
#ifdef OPENEMS_HIP_AS_CUDA
	DiscardBlock();
#endif
	const bool timed = HIP_KernelTimes::Enabled();
	if (timed)
		HIP_KernelTimes::Begin(d->Stream());
	// the index arithmetic in 32 bit where all values of a field have such an index (fewer instructions)
	const bool a32 = GPU_FieldIndex32(d->numCells);
	if (d->cm_index16)
		a32 ? HIP_LaunchFused<uint16_t, uint32_t>(d) : HIP_LaunchFused<uint16_t, uint64_t>(d);
	else
		a32 ? HIP_LaunchFused<uint32_t, uint32_t>(d) : HIP_LaunchFused<uint32_t, uint64_t>(d);
	d->CheckLaunch("cm_fused");
	if (timed)
		HIP_KernelTimes::End(d->Stream(), "cm_fused");
	// the new voltages for the hooks; the old currents stay until SeamUpdate(), the hooks between read them
	std::swap(d->volt, d->fused.volt);
	std::swap(d->cm_field[0].state, d->fused.vstate);
}

void GPU_Backend_HIP::SeamUpdate()
{
#ifdef OPENEMS_HIP_AS_CUDA
	DiscardBlock();
#endif
	Impl::Fused& f = d->fused;
	if (f.count)
	{
		if (d->cm_index16)
			HIP_Launch(d, "cm_late_currents", cm_late_currents<uint16_t>, f.count, 1, 1, d->curr, f.curr, (const float*)d->volt,
			           (const uint16_t*)d->cm_index[1], d->cm_field[1], d->dim, (const uint64_t*)f.list, (uint64_t)f.count);
		else
			HIP_Launch(d, "cm_late_currents", cm_late_currents<uint32_t>, f.count, 1, 1, d->curr, f.curr, (const float*)d->volt,
			           (const uint32_t*)d->cm_index[1], d->cm_field[1], d->dim, (const uint64_t*)f.list, (uint64_t)f.count);
	}
	std::swap(d->curr, f.curr);
}
