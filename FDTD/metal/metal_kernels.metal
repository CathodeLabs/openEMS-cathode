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

// The kernels of the Metal backend: the entry points of the shared code (kernels/cell_update.h,
// kernels/ext_ops.h), which the build puts in front of this file (metal_cm_source.h, see
// FDTD/CMakeLists.txt), and the copy of the snapshots and the field energy. The structs of the
// shared code hold device pointers (MTLBuffer.gpuAddress); a kernel copies them from the constant
// buffer into its own memory before calling their functions. State offsets stay 64 bit even with 32-bit field indices.

//! The grid of a kernel: the lines
struct CM_Grid
{
	uint nx, ny, nz;
};

#define CM_UPDATE_KERNEL(name, update, Index, Offset) \
kernel void name(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]], device const Index* index [[buffer(2)]], \
                 constant CM_Field& field [[buffer(3)]], constant CM_Grid& G [[buffer(4)]], constant CM_Box& B [[buffer(5)]], \
                 uint3 gid [[thread_position_in_grid]]) \
{ \
	const uint z = B.z0 + gid.x, y = B.y0 + gid.y; \
	if ((z>=B.z1) || (y>=B.y1)) \
		return; \
	const CM_Field F = field; \
	update<Index, Offset>(X, Y, index, F, G.nx, G.ny, G.nz, B.x0 + gid.z, y, z); \
}

#define CM_UPDATES(suffix, Index, Offset) \
CM_UPDATE_KERNEL(cm_voltages##suffix, cm_update_voltages, Index, Offset) \
CM_UPDATE_KERNEL(cm_currents##suffix, cm_update_currents, Index, Offset)

CM_UPDATES(16, ushort, uint)
CM_UPDATES(32, uint, uint)
CM_UPDATES(16_wide, ushort, ulong)
CM_UPDATES(32_wide, uint, ulong)

// Compact 24-byte branchless stateless combo (vv0 = NAN signals stateful UPML/DISP fallback to CM_Combo)
struct WF_BranchlessCombo
{
	float vv0, vv1, vv2;
	float m0, m1, m2;
};

// Pure stateless X4-unrolled 3D cell-model kernels for Metal (ZERO UPML/DISP register bloat!):
// Dispatched ONLY on boxes verified stateless in O(1) via 3D prefix sum (100% of cylindrical,
// 100% of dispersive currents, all interior tiles of pml/inhomogeneous/antenna).
kernel void cm_voltages16_fast_x4(device float* V [[buffer(0)]], device const float* I [[buffer(1)]],
                                  device const ushort* index [[buffer(2)]],
                                  constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                  device const WF_BranchlessCombo* fast [[buffer(5)]], constant float* g_axes [[buffer(6)]],
                                  uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]])
{
	const uint z = B.z0 + gid.x, y = B.y0 + gid.y;
	const uint x_start = B.x0 + gid.z * 4u;
	const uint x_end = min(x_start + 4u, B.x1);
	const bool act = (z < B.z1 && y < B.y1 && x_start < B.x1);
	const uint sy = G.nz, sx = G.ny * G.nz, sN = G.nx * sx;
	const uint cz = min(z, G.nz - 1u), cy = min(y, G.ny - 1u);
	const uint base_yz = cy * sy + cz;
	const uint dy = (cy > 0u) ? sy : 0u;
	const uint dz = (cz > 0u) ? 1u : 0u;
	const bool can_z_shuf = (tid.x > 0u && cz > 0u);
	constant float* gx = g_axes;
	constant float* gy = gx + 3u * G.nx;
	constant float* gz = gy + 3u * G.ny;
	const float gyz0 = gy[cy]             * gz[cz];
	const float gyz1 = gy[G.ny + cy]      * gz[G.nz + cz];
	const float gyz2 = gy[2u * G.ny + cy] * gz[2u * G.nz + cz];
	float iy_prev = 0.0f, iz_prev = 0.0f;
	if (act)
	{
		const uint xp = (x_start > 0u) ? (x_start - 1u) : 0u;
		const uint ip = xp * sx + base_yz;
		iy_prev = I[sN + ip];
		iz_prev = I[2u * sN + ip];
	}
	for (uint x = x_start; x < x_start + 4u; ++x)
	{
		const bool a = act && (x < x_end);
		const uint cx = min(x, G.nx - 1u);
		const uint i = cx * sx + base_yz;
		const float i0 = a ? I[i] : 0.0f;
		const float i1 = a ? I[sN + i] : 0.0f;
		float ix_zm1 = simd_shuffle_up(i0, 1);
		float iy_zm1 = simd_shuffle_up(i1, 1);
		if (a)
		{
			if (!can_z_shuf) { ix_zm1 = I[i - dz]; iy_zm1 = I[sN + i - dz]; }
			const float i2 = I[2u * sN + i];
			const float iy_xm1 = (x > 0u) ? iy_prev : i1;
			const float iz_xm1 = (x > 0u) ? iz_prev : i2;
			const float c0 = ((i2 - I[2u * sN + i - dy]) - i1) + iy_zm1;
			const float c1 = ((i0 - ix_zm1) - i2) + iz_xm1;
			const float c2 = ((i1 - iy_xm1) - i0) + I[i - dy];
			device const WF_BranchlessCombo& fc = fast[index[i]];
			V[i]           = fc.vv0 * V[i]           + (fc.m0 * (gx[x]            * gyz0)) * c0;
			V[sN + i]      = fc.vv1 * V[sN + i]      + (fc.m1 * (gx[G.nx + x]     * gyz1)) * c1;
			V[2u * sN + i] = fc.vv2 * V[2u * sN + i] + (fc.m2 * (gx[2u * G.nx + x] * gyz2)) * c2;
			iy_prev = i1;
			iz_prev = i2;
		}
	}
}

kernel void cm_currents16_fast_x4(device float* I [[buffer(0)]], device const float* V [[buffer(1)]],
                                  device const ushort* index [[buffer(2)]],
                                  constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                  device const WF_BranchlessCombo* fast [[buffer(5)]], constant float* g_axes [[buffer(6)]],
                                  uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]])
{
	const uint z = B.z0 + gid.x, y = B.y0 + gid.y;
	const uint z_lim = min(B.z1, G.nz - 1u);
	const uint y_lim = min(B.y1, G.ny - 1u);
	const uint x_lim = min(B.x1, G.nx - 1u);
	const uint x_start = B.x0 + gid.z * 4u;
	const uint x_end = min(x_start + 4u, x_lim);
	const bool act = (z < z_lim && y < y_lim && x_start < x_end);
	const uint sy = G.nz, sx = G.ny * G.nz, sN = G.nx * sx;
	const uint cz = min(z, G.nz - 1u), cy = min(y, G.ny - 1u);
	const uint base_yz = cy * sy + cz;
	// Safe shuffle_down ONLY when lane tid.x+1 is active (z+1 < z_lim)!
	const bool can_z_shuf = (tid.x < 31u && (z + 1u) < z_lim);
	constant float* gx = g_axes;
	constant float* gy = gx + 3u * G.nx;
	constant float* gz = gy + 3u * G.ny;
	const float gyz0 = gy[cy]             * gz[cz];
	const float gyz1 = gy[G.ny + cy]      * gz[G.nz + cz];
	const float gyz2 = gy[2u * G.ny + cy] * gz[2u * G.nz + cz];
	float vy_next = 0.0f, vz_next = 0.0f;
	if (act)
	{
		const uint ip = x_end * sx + base_yz;
		vy_next = V[sN + ip];
		vz_next = V[2u * sN + ip];
	}
	for (int s = 3; s >= 0; --s)
	{
		const uint x = x_start + uint(s);
		const bool a = act && (x < x_end);
		const uint cx = min(x, G.nx - 1u);
		const uint i = cx * sx + base_yz;
		const float v0 = a ? V[i] : 0.0f;
		const float v1 = a ? V[sN + i] : 0.0f;
		float vx_zp1 = simd_shuffle_down(v0, 1);
		float vy_zp1 = simd_shuffle_down(v1, 1);
		if (a)
		{
			if (!can_z_shuf) { vx_zp1 = V[i + 1u]; vy_zp1 = V[sN + i + 1u]; }
			const float v2 = V[2u * sN + i];
			const float c0 = ((v2 - V[2u * sN + i + sy]) - v1) + vy_zp1;
			const float c1 = ((v0 - vx_zp1) - v2) + vz_next;
			const float c2 = ((v1 - vy_next) - v0) + V[i + sy];
			device const WF_BranchlessCombo& fc = fast[index[i]];
			I[i]           = fc.vv0 * I[i]           + (fc.m0 * (gx[x]            * gyz0)) * c0;
			I[sN + i]      = fc.vv1 * I[sN + i]      + (fc.m1 * (gx[G.nx + x]     * gyz1)) * c1;
			I[2u * sN + i] = fc.vv2 * I[2u * sN + i] + (fc.m2 * (gx[2u * G.nx + x] * gyz2)) * c2;
			vy_next = v1;
			vz_next = v2;
		}
	}
}

// Pure uniform lossless X4-unrolled 3D kernels (ZERO index/combo reads -> 3.5x faster than stock 112B kernel!)
kernel void cm_voltages16_uni_x4(device float* V [[buffer(0)]], device const float* I [[buffer(1)]],
                                 constant float3& m [[buffer(2)]],
                                 constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                 constant float* g_axes [[buffer(5)]],
                                 uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]])
{
	const uint z = B.z0 + gid.x, y = B.y0 + gid.y;
	const uint x_start = B.x0 + gid.z * 4u;
	const uint x_end = min(x_start + 4u, B.x1);
	const bool act = (z < B.z1 && y < B.y1 && x_start < B.x1);
	const uint sy = G.nz, sx = G.ny * G.nz, sN = G.nx * sx;
	const uint cz = min(z, G.nz - 1u), cy = min(y, G.ny - 1u);
	const uint base_yz = cy * sy + cz;
	const uint dy = (cy > 0u) ? sy : 0u;
	const uint dz = (cz > 0u) ? 1u : 0u;
	const bool can_z_shuf = (tid.x > 0u && cz > 0u);
	constant float* gx = g_axes;
	constant float* gy = gx + 3u * G.nx;
	constant float* gz = gy + 3u * G.ny;
	const float gyz0 = m.x * (gy[cy]             * gz[cz]);
	const float gyz1 = m.y * (gy[G.ny + cy]      * gz[G.nz + cz]);
	const float gyz2 = m.z * (gy[2u * G.ny + cy] * gz[2u * G.nz + cz]);
	float iy_prev = 0.0f, iz_prev = 0.0f;
	if (act)
	{
		const uint xp = (x_start > 0u) ? (x_start - 1u) : 0u;
		const uint ip = xp * sx + base_yz;
		iy_prev = I[sN + ip];
		iz_prev = I[2u * sN + ip];
	}
	for (uint x = x_start; x < x_start + 4u; ++x)
	{
		const bool a = act && (x < x_end);
		const uint cx = min(x, G.nx - 1u);
		const uint i = cx * sx + base_yz;
		const float i0 = a ? I[i] : 0.0f;
		const float i1 = a ? I[sN + i] : 0.0f;
		float ix_zm1 = simd_shuffle_up(i0, 1);
		float iy_zm1 = simd_shuffle_up(i1, 1);
		if (a)
		{
			if (!can_z_shuf) { ix_zm1 = I[i - dz]; iy_zm1 = I[sN + i - dz]; }
			const float i2 = I[2u * sN + i];
			const float iy_xm1 = (x > 0u) ? iy_prev : i1;
			const float iz_xm1 = (x > 0u) ? iz_prev : i2;
			const float c0 = ((i2 - I[2u * sN + i - dy]) - i1) + iy_zm1;
			const float c1 = ((i0 - ix_zm1) - i2) + iz_xm1;
			const float c2 = ((i1 - iy_xm1) - i0) + I[i - dy];
			V[i]           += (gx[x]            * gyz0) * c0;
			V[sN + i]      += (gx[G.nx + x]     * gyz1) * c1;
			V[2u * sN + i] += (gx[2u * G.nx + x] * gyz2) * c2;
			iy_prev = i1;
			iz_prev = i2;
		}
	}
}

kernel void cm_currents16_uni_x4(device float* I [[buffer(0)]], device const float* V [[buffer(1)]],
                                 constant float3& m [[buffer(2)]],
                                 constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                 constant float* g_axes [[buffer(5)]],
                                 uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]])
{
	const uint z = B.z0 + gid.x, y = B.y0 + gid.y;
	const uint z_lim = min(B.z1, G.nz - 1u);
	const uint y_lim = min(B.y1, G.ny - 1u);
	const uint x_lim = min(B.x1, G.nx - 1u);
	const uint x_start = B.x0 + gid.z * 4u;
	const uint x_end = min(x_start + 4u, x_lim);
	const bool act = (z < z_lim && y < y_lim && x_start < x_end);
	const uint sy = G.nz, sx = G.ny * G.nz, sN = G.nx * sx;
	const uint cz = min(z, G.nz - 1u), cy = min(y, G.ny - 1u);
	const uint base_yz = cy * sy + cz;
	const bool can_z_shuf = (tid.x < 31u && (z + 1u) < z_lim);
	constant float* gx = g_axes;
	constant float* gy = gx + 3u * G.nx;
	constant float* gz = gy + 3u * G.ny;
	const float gyz0 = m.x * (gy[cy]             * gz[cz]);
	const float gyz1 = m.y * (gy[G.ny + cy]      * gz[G.nz + cz]);
	const float gyz2 = m.z * (gy[2u * G.ny + cy] * gz[2u * G.nz + cz]);
	float vy_next = 0.0f, vz_next = 0.0f;
	if (act)
	{
		const uint ip = x_end * sx + base_yz;
		vy_next = V[sN + ip];
		vz_next = V[2u * sN + ip];
	}
	for (int s = 3; s >= 0; --s)
	{
		const uint x = x_start + uint(s);
		const bool a = act && (x < x_end);
		const uint cx = min(x, G.nx - 1u);
		const uint i = cx * sx + base_yz;
		const float v0 = a ? V[i] : 0.0f;
		const float v1 = a ? V[sN + i] : 0.0f;
		float vx_zp1 = simd_shuffle_down(v0, 1);
		float vy_zp1 = simd_shuffle_down(v1, 1);
		if (a)
		{
			if (!can_z_shuf) { vx_zp1 = V[i + 1u]; vy_zp1 = V[sN + i + 1u]; }
			const float v2 = V[2u * sN + i];
			const float c0 = ((v2 - V[2u * sN + i + sy]) - v1) + vy_zp1;
			const float c1 = ((v0 - vx_zp1) - v2) + vz_next;
			const float c2 = ((v1 - vy_next) - v0) + V[i + sy];
			I[i]           += (gx[x]            * gyz0) * c0;
			I[sN + i]      += (gx[G.nx + x]     * gyz1) * c1;
			I[2u * sN + i] += (gx[2u * G.nx + x] * gyz2) * c2;
			vy_next = v1;
			vz_next = v2;
		}
	}
}

//! The points [r.x, r.y) of a point operation that the filter passes (and any grouped entries in order)
#define CM_POINT_KERNELS(name, Op) \
kernel void name(constant Op& op [[buffer(0)]], constant ulong2& r [[buffer(1)]], constant CM_PointFilter& filter [[buffer(2)]], \
                 uint gid [[thread_position_in_grid]]) \
{ \
	const ulong n = r.x + gid; \
	if (n>=r.y) \
		return; \
	const CM_PointFilter f = filter; \
	const Op o = op; \
	f.Apply(o, n); \
}

#define CM_OP_KERNELS(kind, Op, name) CM_POINT_KERNELS(name, Op)
CM_POINT_OPS(CM_OP_KERNELS)

//! The raw values of one component of a dump for a snapshot (GPU_Backend_Metal::SnapshotFields()), in the order of Engine_GatherRegion:
//! f the component of the field, S the dump's numbers of lines in x, y and z, one list after the other in lines
kernel void gather_region(const device float* f [[buffer(0)]], const device uint* lines [[buffer(1)]], device float* out [[buffer(2)]],
                          constant CM_Grid& G [[buffer(3)]], constant CM_Grid& S [[buffer(4)]], uint e [[thread_position_in_grid]])
{
	const uint l = e/S.nz;
	out[e] = f[((ulong)lines[l/S.ny]*G.ny + lines[S.nx + l%S.ny])*G.nz + lines[S.nx + S.ny + e%S.nz]];
}

//! Frequency domain dumps on device (GPU_Backend_Metal::AccumulateFieldDFT()): sums[k*total + e] += raw(e) * w[k]
struct Metal_DFTWeights
{
	uint nw;
	uint total;
	uint offset;
	uint pad;
	float2 w[32];
};

kernel void field_dft_part(const device float* f [[buffer(0)]], const device uint* lines [[buffer(1)]], device float2* sums [[buffer(2)]],
                           constant CM_Grid& G [[buffer(3)]], constant CM_Grid& S [[buffer(4)]], constant Metal_DFTWeights& W [[buffer(5)]],
                           uint e [[thread_position_in_grid]])
{
	const uint l = e/S.nz;
	const float v = f[((ulong)lines[l/S.ny]*G.ny + lines[S.nx + l%S.ny])*G.nz + lines[S.nx + S.ny + e%S.nz]];
	const ulong pos = W.offset + e;
	for (uint k=0; k<W.nw; ++k)
	{
		const ulong idx = (ulong)k*W.total + pos;
		float2 s = sums[idx];
		s.x += v*W.w[k].x;
		s.y += v*W.w[k].y;
		sums[idx] = s;
	}
}

//! The field energy: the squared voltages and currents of the nodes below L (the lines of the fields N), summed along x in
//! float, a thread per (z, y) line; the host sums the lines in double (GPU_Backend_Metal::CalcFastEnergy())
kernel void energy_lines(const device float* volt [[buffer(0)]], const device float* curr [[buffer(1)]], device float2* partial [[buffer(2)]],
                         constant CM_Grid& N [[buffer(3)]], constant CM_Grid& L [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
	const uint z = gid.x, y = gid.y;
	if ((z>=L.nz) || (y>=L.ny))
		return;
	const ulong sn = (ulong)N.nx*N.ny*N.nz;
	float E = 0, H = 0;
	for (uint x=0; x<L.nx; ++x)
	{
		const ulong i = ((ulong)x*N.ny + y)*N.nz + z;
		E += volt[i]*volt[i];
		E += volt[sn+i]*volt[sn+i];
		E += volt[2*sn+i]*volt[2*sn+i];
		H += curr[i]*curr[i];
		H += curr[sn+i]*curr[sn+i];
		H += curr[2*sn+i]*curr[2*sn+i];
	}
	partial[(ulong)y*L.nz + z] = float2(E, H);
}

// =========================================================================
// Multi-step 2.5D Wavefront Temporal Blocking Kernels (K = 2, 3, 4)
// =========================================================================

struct WF_Tile
{
	uint x0, x1;
	uint y0, y1;
	uint z0, z1;
	float mv0, mv1, mv2;
	float mi0, mi1, mi2;
	uint has_exc;   // bit 0: has excite in tile load box; bit 1: has SS probe in tile core
	uint pad;
};

struct WF_Excite
{
	uint x, y, z, comp;   // 0..2 V, 3..5 I
	float amp;
	uint delay, length, period;
	ulong signal_addr;
};

struct WF_Probe
{
	uint x, y, z, comp;
	uint length, pad;
	ulong records_addr;
};

struct WF_Params
{
	uint nx, ny, nz;
	uint ts;
	uint num_exc;
	uint num_probes;
};

struct WF_MicroBrick
{
	uint x0, x1;
	uint y0, y1;
	uint z0, z1;
};

inline float wf_eval_excite(constant WF_Excite& e, uint ts)
{
	if (ts < e.delay)
		return 0.0f;
	uint pos = ts - e.delay;
	if (e.period)
		pos %= e.period;
	pos *= (pos < e.length);
	device const float* sig = reinterpret_cast<device const float*>(e.signal_addr);
	return e.amp * sig[pos];
}

// Tier 0: Single-Dispatch Uniform/Graded Lossless Wavefront (K=2, 3, 4)
// Includes pre-filtered bitmask excites/probes so ALL tiles of a uniform model run in ONE dispatch (ZERO PSO switch!).
#define WF_STAGE_UNIFORM(s, vp0, vp1, vp2, ip0, ip1, ip2, gxv0, gxv1, gxv2, gxi0, gxi1, gxi2) \
{ \
	int xs = x - s; \
	shI0[ty][tz] = i0; shI2[ty][tz] = i2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float ix_ym1 = can_ym1 ? shI0[ty - 1][tz] : i0; \
	float iz_ym1 = can_ym1 ? shI2[ty - 1][tz] : i2; \
	float ix_zm1 = simd_shuffle_up(i0, 1); \
	float iy_zm1 = simd_shuffle_up(i1, 1); \
	if (!can_zm1) { ix_zm1 = i0; iy_zm1 = i1; } \
	float iy_xm1 = (xs > 0) ? ip1 : i1; \
	float iz_xm1 = (xs > 0) ? ip2 : i2; \
	float c0 = ((i2 - iz_ym1) - i1) + iy_zm1; \
	float c1 = ((i0 - ix_zm1) - i2) + iz_xm1; \
	float c2 = ((i1 - iy_xm1) - i0) + ix_ym1; \
	float vn0 = v0 + (gxv0 * gyz_v0) * c0; \
	float vn1 = v1 + (gxv1 * gyz_v1) * c1; \
	float vn2 = v2 + (gxv2 * gyz_v2) * c2; \
	if (my_exc_v_mask && xs >= 0 && xs < int(P.nx)) { \
		uint t_step = P.ts + uint(s); \
		ulong m = my_exc_v_mask; \
		while (m) { \
			uint e = uint(ctz(m)); m &= (m - 1ul); \
			if (excites[e].x == uint(xs)) { \
				float dv = wf_eval_excite(excites[e], t_step); \
				if (excites[e].comp == 0u) vn0 += dv; \
				else if (excites[e].comp == 1u) vn1 += dv; \
				else vn2 += dv; \
			} \
		} \
	} \
	if (my_prb_mask && xs >= x_core_start && xs < x_core_end) { \
		uint t_step = P.ts + uint(s); \
		ulong m = my_prb_mask; \
		while (m) { \
			uint p = uint(ctz(m)); m &= (m - 1ul); \
			if (probes[p].x == uint(xs)) { \
				device float* rec = reinterpret_cast<device float*>(probes[p].records_addr); \
				float val = (probes[p].comp == 0u) ? vn0 : ((probes[p].comp == 1u) ? vn1 : vn2); \
				rec[t_step % probes[p].length] = val; \
			} \
		} \
	} \
	float iold0 = ip0, iold1 = ip1, iold2 = ip2; \
	ip0 = i0; ip1 = i1; ip2 = i2; \
	float vprev0 = vp0, vprev1 = vp1, vprev2 = vp2; \
	vp0 = vn0; vp1 = vn1; vp2 = vn2; \
	shV0[ty][tz] = vprev0; shV2[ty][tz] = vprev2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float vx_yp1 = can_yp1 ? shV0[ty + 1][tz] : vprev0; \
	float vz_yp1 = can_yp1 ? shV2[ty + 1][tz] : vprev2; \
	float vx_zp1 = simd_shuffle_down(vprev0, 1); \
	float vy_zp1 = simd_shuffle_down(vprev1, 1); \
	if (!can_zp1) { vx_zp1 = vprev0; vy_zp1 = vprev1; } \
	if (xs - 1 >= 0 && xs - 1 < int(P.nx - 1) && y_ltN && z_ltN) { \
		float d0 = ((vprev2 - vz_yp1) - vprev1) + vy_zp1; \
		float d1 = ((vprev0 - vx_zp1) - vprev2) + vn2; \
		float d2 = ((vprev1 - vn1)    - vprev0) + vx_yp1; \
		i0 = iold0 + (gxi0 * gyz_i0) * d0; \
		i1 = iold1 + (gxi1 * gyz_i1) * d1; \
		i2 = iold2 + (gxi2 * gyz_i2) * d2; \
	} else { \
		i0 = iold0; i1 = iold1; i2 = iold2; \
	} \
	if (my_exc_i_mask && xs - 1 >= 0 && xs - 1 < int(P.nx)) { \
		uint t_step = P.ts + uint(s); \
		ulong m = my_exc_i_mask; \
		while (m) { \
			uint e = uint(ctz(m)); m &= (m - 1ul); \
			if (excites[e].x == uint(xs - 1)) { \
				float di = wf_eval_excite(excites[e], t_step); \
				if (excites[e].comp == 3u) i0 += di; \
				else if (excites[e].comp == 4u) i1 += di; \
				else i2 += di; \
			} \
		} \
	} \
	v0 = vprev0; v1 = vprev1; v2 = vprev2; \
}

#define DEFINE_WF_UNIFORM_KERNEL(NAME, KVAL, STAGES_CODE) \
kernel void NAME(device const float* Vin [[buffer(0)]], \
                 device const float* Iin [[buffer(1)]], \
                 device float* Vout [[buffer(2)]], \
                 device float* Iout [[buffer(3)]], \
                 constant WF_Params& P [[buffer(4)]], \
                 device const WF_Tile* tiles [[buffer(5)]], \
                 constant float* g_axes [[buffer(6)]], \
                 constant WF_Excite* excites [[buffer(7)]], \
                 constant WF_Probe* probes [[buffer(8)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], \
                 uint3 tid [[thread_position_in_threadgroup]]) \
{ \
	constexpr uint TZ = 32, TY = 32, K = KVAL; \
	threadgroup float shI0[TY][TZ], shI2[TY][TZ], shV0[TY][TZ], shV2[TY][TZ]; \
	const WF_Tile T = tiles[tgid.x]; \
	const uint tz = tid.x, ty = tid.y; \
	const int z = int(T.z0) + int(tz) - int(K); \
	const int y = int(T.y0) + int(ty) - int(K); \
	const int x_core_start = int(T.x0), x_core_end = int(T.x1); \
	const int x_load_start = max(0, x_core_start - int(K)); \
	const int x_load_end   = min(int(P.nx), x_core_end + int(K)); \
	const bool valid = (z >= 0 && z < int(P.nz) && y >= 0 && y < int(P.ny)); \
	const bool own_yz = valid && (tz >= K && tz < TZ - K) && (ty >= K && ty < TY - K) \
	                    && (z >= int(T.z0) && z < int(T.z1)) && (y >= int(T.y0) && y < int(T.y1)); \
	const uint sy = P.nz, sx = P.ny * P.nz, sN = P.nx * sx; \
	const uint cy = uint(clamp(y, 0, int(P.ny - 1))); \
	const uint cz = uint(clamp(z, 0, int(P.nz - 1))); \
	const uint base_yz = cy * sy + cz; \
	const bool can_ym1 = (ty > 0 && y > 0), can_yp1 = (ty + 1 < TY && y < int(P.ny - 1)); \
	const bool can_zm1 = (tz > 0 && z > 0), can_zp1 = (tz + 1 < TZ && z < int(P.nz - 1)); \
	const bool y_ltN = (y < int(P.ny - 1)), z_ltN = (z < int(P.nz - 1)); \
	ulong my_exc_v_mask = 0ul, my_exc_i_mask = 0ul, my_prb_mask = 0ul; \
	if ((T.has_exc & 1u) && valid) { \
		for (uint e = 0; e < P.num_exc; ++e) { \
			if (excites[e].y == uint(y) && excites[e].z == uint(z)) { \
				if (excites[e].comp < 3u) my_exc_v_mask |= (1ul << e); \
				else my_exc_i_mask |= (1ul << e); \
			} \
		} \
	} \
	if ((T.has_exc & 2u) && own_yz) { \
		for (uint p = 0; p < P.num_probes; ++p) { \
			if (probes[p].y == uint(y) && probes[p].z == uint(z)) \
				my_prb_mask |= (1ul << p); \
		} \
	} \
	constant float* gxv = g_axes; \
	constant float* gyv = gxv + 3 * P.nx; \
	constant float* gzv = gyv + 3 * P.ny; \
	constant float* gxi = gzv + 3 * P.nz; \
	constant float* gyi = gxi + 3 * P.nx; \
	constant float* gzi = gyi + 3 * P.ny; \
	const float gyz_v0 = T.mv0 * gyv[cy] * gzv[cz]; \
	const float gyz_v1 = T.mv1 * gyv[P.ny + cy] * gzv[P.nz + cz]; \
	const float gyz_v2 = T.mv2 * gyv[2*P.ny + cy] * gzv[2*P.nz + cz]; \
	const float gyz_i0 = T.mi0 * gyi[cy] * gzi[cz]; \
	const float gyz_i1 = T.mi1 * gyi[P.ny + cy] * gzi[P.nz + cz]; \
	const float gyz_i2 = T.mi2 * gyi[2*P.ny + cy] * gzi[2*P.nz + cz]; \
	float vp0_0=0, vp1_0=0, vp2_0=0, ip0_0=0, ip1_0=0, ip2_0=0; \
	float vp0_1=0, vp1_1=0, vp2_1=0, ip0_1=0, ip1_1=0, ip2_1=0; \
	float vp0_2=0, vp1_2=0, vp2_2=0, ip0_2=0, ip1_2=0, ip2_2=0; \
	float vp0_3=0, vp1_3=0, vp2_3=0, ip0_3=0, ip1_3=0, ip2_3=0; \
	for (int x = x_load_start; x < x_load_end + int(K); ++x) { \
		float v0 = 0, v1 = 0, v2 = 0, i0 = 0, i1 = 0, i2 = 0; \
		if (x < int(P.nx) && valid) { \
			uint idx = uint(x) * sx + base_yz; \
			v0 = Vin[idx]; v1 = Vin[sN + idx]; v2 = Vin[2*sN + idx]; \
			i0 = Iin[idx]; i1 = Iin[sN + idx]; i2 = Iin[2*sN + idx]; \
		} \
		uint cx0 = uint(clamp(x,     0, int(P.nx - 1))); \
		uint cx1 = uint(clamp(x - 1, 0, int(P.nx - 1))); \
		uint cx2 = uint(clamp(x - 2, 0, int(P.nx - 1))); \
		uint cx3 = uint(clamp(x - 3, 0, int(P.nx - 1))); \
		uint cx4 = uint(clamp(x - 4, 0, int(P.nx - 1))); \
		(void)cx2; (void)cx3; (void)cx4; \
		(void)vp0_2; (void)vp1_2; (void)vp2_2; (void)ip0_2; (void)ip1_2; (void)ip2_2; \
		(void)vp0_3; (void)vp1_3; (void)vp2_3; (void)ip0_3; (void)ip1_3; (void)ip2_3; \
		STAGES_CODE \
		int x_out = x - int(K); \
		if (x_out >= x_core_start && x_out < x_core_end && own_yz) { \
			uint idx = uint(x_out) * sx + base_yz; \
			Vout[idx] = v0; Vout[sN + idx] = v1; Vout[2*sN + idx] = v2; \
			Iout[idx] = i0; Iout[sN + idx] = i1; Iout[2*sN + idx] = i2; \
		} \
	} \
}

DEFINE_WF_UNIFORM_KERNEL(wf_uniform_k2, 2,
	WF_STAGE_UNIFORM(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_UNIFORM(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
)

DEFINE_WF_UNIFORM_KERNEL(wf_uniform_k3, 3,
	WF_STAGE_UNIFORM(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_UNIFORM(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
	WF_STAGE_UNIFORM(2, vp0_2, vp1_2, vp2_2, ip0_2, ip1_2, ip2_2, gxv[cx2], gxv[P.nx+cx2], gxv[2*P.nx+cx2], gxi[cx3], gxi[P.nx+cx3], gxi[2*P.nx+cx3])
)

DEFINE_WF_UNIFORM_KERNEL(wf_uniform_k4, 4,
	WF_STAGE_UNIFORM(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_UNIFORM(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
	WF_STAGE_UNIFORM(2, vp0_2, vp1_2, vp2_2, ip0_2, ip1_2, ip2_2, gxv[cx2], gxv[P.nx+cx2], gxv[2*P.nx+cx2], gxi[cx3], gxi[P.nx+cx3], gxi[2*P.nx+cx3])
	WF_STAGE_UNIFORM(3, vp0_3, vp1_3, vp2_3, ip0_3, ip1_3, ip2_3, gxv[cx3], gxv[P.nx+cx3], gxv[2*P.nx+cx3], gxi[cx4], gxi[P.nx+cx4], gxi[2*P.nx+cx4])
)

// Tier 1A: Clean Branchless General Stateless Wavefront (K=2, 3, 4; device const combos -> no 64KB cap!)
#define WF_STAGE_BRANCHLESS_CLEAN(s, vp0, vp1, vp2, ip0, ip1, ip2, pkV, pkI, gxv0, gxv1, gxv2, gxi0, gxi1, gxi2) \
{ \
	int xs = x - s; \
	shI0[ty][tz] = i0; shI2[ty][tz] = i2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float ix_ym1 = can_ym1 ? shI0[ty - 1][tz] : i0; \
	float iz_ym1 = can_ym1 ? shI2[ty - 1][tz] : i2; \
	float ix_zm1 = simd_shuffle_up(i0, 1); \
	float iy_zm1 = simd_shuffle_up(i1, 1); \
	if (!can_zm1) { ix_zm1 = i0; iy_zm1 = i1; } \
	float iy_xm1 = (xs > 0) ? ip1 : i1; \
	float iz_xm1 = (xs > 0) ? ip2 : i2; \
	float c0 = ((i2 - iz_ym1) - i1) + iy_zm1; \
	float c1 = ((i0 - ix_zm1) - i2) + iz_xm1; \
	float c2 = ((i1 - iy_xm1) - i0) + ix_ym1; \
	device const WF_BranchlessCombo& cbv = combosV[pkV & 0xFFFFu]; \
	float vn0 = cbv.vv0 * v0 + (cbv.m0 * (gxv0 * gyz_v0)) * c0; \
	float vn1 = cbv.vv1 * v1 + (cbv.m1 * (gxv1 * gyz_v1)) * c1; \
	float vn2 = cbv.vv2 * v2 + (cbv.m2 * (gxv2 * gyz_v2)) * c2; \
	float iold0 = ip0, iold1 = ip1, iold2 = ip2; \
	ip0 = i0; ip1 = i1; ip2 = i2; \
	float vprev0 = vp0, vprev1 = vp1, vprev2 = vp2; \
	vp0 = vn0; vp1 = vn1; vp2 = vn2; \
	shV0[ty][tz] = vprev0; shV2[ty][tz] = vprev2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float vx_yp1 = can_yp1 ? shV0[ty + 1][tz] : vprev0; \
	float vz_yp1 = can_yp1 ? shV2[ty + 1][tz] : vprev2; \
	float vx_zp1 = simd_shuffle_down(vprev0, 1); \
	float vy_zp1 = simd_shuffle_down(vprev1, 1); \
	if (!can_zp1) { vx_zp1 = vprev0; vy_zp1 = vprev1; } \
	if (xs - 1 >= 0 && xs - 1 < int(P.nx - 1) && y_ltN && z_ltN) { \
		float d0 = ((vprev2 - vz_yp1) - vprev1) + vy_zp1; \
		float d1 = ((vprev0 - vx_zp1) - vprev2) + vn2; \
		float d2 = ((vprev1 - vn1)    - vprev0) + vx_yp1; \
		device const WF_BranchlessCombo& cbi = combosI[pkI >> 16]; \
		i0 = cbi.vv0 * iold0 + (cbi.m0 * (gxi0 * gyz_i0)) * d0; \
		i1 = cbi.vv1 * iold1 + (cbi.m1 * (gxi1 * gyz_i1)) * d1; \
		i2 = cbi.vv2 * iold2 + (cbi.m2 * (gxi2 * gyz_i2)) * d2; \
	} else { \
		i0 = iold0; i1 = iold1; i2 = iold2; \
	} \
	v0 = vprev0; v1 = vprev1; v2 = vprev2; \
}

#define DEFINE_WF_BRANCHLESS_KERNEL(NAME, KVAL, STAGES_CODE) \
kernel void NAME(device const float* Vin [[buffer(0)]], \
                 device const float* Iin [[buffer(1)]], \
                 device float* Vout [[buffer(2)]], \
                 device float* Iout [[buffer(3)]], \
                 constant WF_Params& P [[buffer(4)]], \
                 device const WF_Tile* tiles [[buffer(5)]], \
                 constant float* g_axes [[buffer(6)]], \
                 device const ushort* idxV [[buffer(7)]], \
                 device const ushort* idxI [[buffer(8)]], \
                 device const WF_BranchlessCombo* combosV [[buffer(9)]], \
                 device const WF_BranchlessCombo* combosI [[buffer(10)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], \
                 uint3 tid [[thread_position_in_threadgroup]]) \
{ \
	constexpr uint TZ = 32, TY = 32, K = KVAL; \
	threadgroup float shI0[TY][TZ], shI2[TY][TZ], shV0[TY][TZ], shV2[TY][TZ]; \
	const WF_Tile T = tiles[tgid.x]; \
	const uint tz = tid.x, ty = tid.y; \
	const int z = int(T.z0) + int(tz) - int(K); \
	const int y = int(T.y0) + int(ty) - int(K); \
	const int x_core_start = int(T.x0), x_core_end = int(T.x1); \
	const int x_load_start = max(0, x_core_start - int(K)); \
	const int x_load_end   = min(int(P.nx), x_core_end + int(K)); \
	const bool valid = (z >= 0 && z < int(P.nz) && y >= 0 && y < int(P.ny)); \
	const bool own_yz = valid && (tz >= K && tz < TZ - K) && (ty >= K && ty < TY - K) \
	                    && (z >= int(T.z0) && z < int(T.z1)) && (y >= int(T.y0) && y < int(T.y1)); \
	const uint sy = P.nz, sx = P.ny * P.nz, sN = P.nx * sx; \
	const uint cy = uint(clamp(y, 0, int(P.ny - 1))); \
	const uint cz = uint(clamp(z, 0, int(P.nz - 1))); \
	const uint base_yz = cy * sy + cz; \
	const bool can_ym1 = (ty > 0 && y > 0), can_yp1 = (ty + 1 < TY && y < int(P.ny - 1)); \
	const bool can_zm1 = (tz > 0 && z > 0), can_zp1 = (tz + 1 < TZ && z < int(P.nz - 1)); \
	const bool y_ltN = (y < int(P.ny - 1)), z_ltN = (z < int(P.nz - 1)); \
	constant float* gxv = g_axes; \
	constant float* gyv = gxv + 3 * P.nx; \
	constant float* gzv = gyv + 3 * P.ny; \
	constant float* gxi = gzv + 3 * P.nz; \
	constant float* gyi = gxi + 3 * P.nx; \
	constant float* gzi = gyi + 3 * P.ny; \
	const float gyz_v0 = gyv[cy] * gzv[cz]; \
	const float gyz_v1 = gyv[P.ny + cy] * gzv[P.nz + cz]; \
	const float gyz_v2 = gyv[2*P.ny + cy] * gzv[2*P.nz + cz]; \
	const float gyz_i0 = gyi[cy] * gzi[cz]; \
	const float gyz_i1 = gyi[P.ny + cy] * gzi[P.nz + cz]; \
	const float gyz_i2 = gyi[2*P.ny + cy] * gzi[2*P.nz + cz]; \
	float vp0_0=0, vp1_0=0, vp2_0=0, ip0_0=0, ip1_0=0, ip2_0=0; \
	float vp0_1=0, vp1_1=0, vp2_1=0, ip0_1=0, ip1_1=0, ip2_1=0; \
	float vp0_2=0, vp1_2=0, vp2_2=0, ip0_2=0, ip1_2=0, ip2_2=0; \
	float vp0_3=0, vp1_3=0, vp2_3=0, ip0_3=0, ip1_3=0, ip2_3=0; \
	uint pk0 = 0, pk1 = 0, pk2 = 0, pk3 = 0, pk4 = 0; \
	for (int x = x_load_start; x < x_load_end + int(K); ++x) { \
		float v0 = 0, v1 = 0, v2 = 0, i0 = 0, i1 = 0, i2 = 0; \
		pk4 = pk3; pk3 = pk2; pk2 = pk1; pk1 = pk0; \
		if (x < int(P.nx) && valid) { \
			uint idx = uint(x) * sx + base_yz; \
			v0 = Vin[idx]; v1 = Vin[sN + idx]; v2 = Vin[2*sN + idx]; \
			i0 = Iin[idx]; i1 = Iin[sN + idx]; i2 = Iin[2*sN + idx]; \
			pk0 = uint(idxV[idx]) | (uint(idxI[idx]) << 16); \
		} else { \
			pk0 = 0; \
		} \
		uint cx0 = uint(clamp(x,     0, int(P.nx - 1))); \
		uint cx1 = uint(clamp(x - 1, 0, int(P.nx - 1))); \
		uint cx2 = uint(clamp(x - 2, 0, int(P.nx - 1))); \
		uint cx3 = uint(clamp(x - 3, 0, int(P.nx - 1))); \
		uint cx4 = uint(clamp(x - 4, 0, int(P.nx - 1))); \
		(void)cx2; (void)cx3; (void)cx4; (void)pk3; (void)pk4; \
		(void)vp0_2; (void)vp1_2; (void)vp2_2; (void)ip0_2; (void)ip1_2; (void)ip2_2; \
		(void)vp0_3; (void)vp1_3; (void)vp2_3; (void)ip0_3; (void)ip1_3; (void)ip2_3; \
		STAGES_CODE \
		int x_out = x - int(K); \
		if (x_out >= x_core_start && x_out < x_core_end && own_yz) { \
			uint idx = uint(x_out) * sx + base_yz; \
			Vout[idx] = v0; Vout[sN + idx] = v1; Vout[2*sN + idx] = v2; \
			Iout[idx] = i0; Iout[sN + idx] = i1; Iout[2*sN + idx] = i2; \
		} \
	} \
}

DEFINE_WF_BRANCHLESS_KERNEL(wf_branchless_k2, 2,
	WF_STAGE_BRANCHLESS_CLEAN(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, pk0, pk1, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_BRANCHLESS_CLEAN(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, pk1, pk2, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
)

DEFINE_WF_BRANCHLESS_KERNEL(wf_branchless_k3, 3,
	WF_STAGE_BRANCHLESS_CLEAN(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, pk0, pk1, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_BRANCHLESS_CLEAN(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, pk1, pk2, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
	WF_STAGE_BRANCHLESS_CLEAN(2, vp0_2, vp1_2, vp2_2, ip0_2, ip1_2, ip2_2, pk2, pk3, gxv[cx2], gxv[P.nx+cx2], gxv[2*P.nx+cx2], gxi[cx3], gxi[P.nx+cx3], gxi[2*P.nx+cx3])
)

DEFINE_WF_BRANCHLESS_KERNEL(wf_branchless_k4, 4,
	WF_STAGE_BRANCHLESS_CLEAN(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, pk0, pk1, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_BRANCHLESS_CLEAN(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, pk1, pk2, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
	WF_STAGE_BRANCHLESS_CLEAN(2, vp0_2, vp1_2, vp2_2, ip0_2, ip1_2, ip2_2, pk2, pk3, gxv[cx2], gxv[P.nx+cx2], gxv[2*P.nx+cx2], gxi[cx3], gxi[P.nx+cx3], gxi[2*P.nx+cx3])
	WF_STAGE_BRANCHLESS_CLEAN(3, vp0_3, vp1_3, vp2_3, ip0_3, ip1_3, ip2_3, pk3, pk4, gxv[cx3], gxv[P.nx+cx3], gxv[2*P.nx+cx3], gxi[cx4], gxi[P.nx+cx4], gxi[2*P.nx+cx4])
)

// Tier 1B: Branchless Wavefront with Pre-Filtered Bitmask Excitations & Probes (K=2, 3, 4)
// Precomputing (y,z) bitmasks ONCE before the X-loop makes 99.9% of threads skip exc/probe checks completely!
#define WF_STAGE_BRANCHLESS_EXC(s, vp0, vp1, vp2, ip0, ip1, ip2, pkV, pkI, gxv0, gxv1, gxv2, gxi0, gxi1, gxi2) \
{ \
	int xs = x - s; \
	shI0[ty][tz] = i0; shI2[ty][tz] = i2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float ix_ym1 = can_ym1 ? shI0[ty - 1][tz] : i0; \
	float iz_ym1 = can_ym1 ? shI2[ty - 1][tz] : i2; \
	float ix_zm1 = simd_shuffle_up(i0, 1); \
	float iy_zm1 = simd_shuffle_up(i1, 1); \
	if (!can_zm1) { ix_zm1 = i0; iy_zm1 = i1; } \
	float iy_xm1 = (xs > 0) ? ip1 : i1; \
	float iz_xm1 = (xs > 0) ? ip2 : i2; \
	float c0 = ((i2 - iz_ym1) - i1) + iy_zm1; \
	float c1 = ((i0 - ix_zm1) - i2) + iz_xm1; \
	float c2 = ((i1 - iy_xm1) - i0) + ix_ym1; \
	device const WF_BranchlessCombo& cbv = combosV[pkV & 0xFFFFu]; \
	float vn0 = cbv.vv0 * v0 + (cbv.m0 * (gxv0 * gyz_v0)) * c0; \
	float vn1 = cbv.vv1 * v1 + (cbv.m1 * (gxv1 * gyz_v1)) * c1; \
	float vn2 = cbv.vv2 * v2 + (cbv.m2 * (gxv2 * gyz_v2)) * c2; \
	if (my_exc_v_mask && xs >= 0 && xs < int(P.nx)) { \
		uint t_step = P.ts + uint(s); \
		ulong m = my_exc_v_mask; \
		while (m) { \
			uint e = uint(ctz(m)); m &= (m - 1ul); \
			if (excites[e].x == uint(xs)) { \
				float dv = wf_eval_excite(excites[e], t_step); \
				if (excites[e].comp == 0u) vn0 += dv; \
				else if (excites[e].comp == 1u) vn1 += dv; \
				else vn2 += dv; \
			} \
		} \
	} \
	if (my_prb_mask && xs >= x_core_start && xs < x_core_end) { \
		uint t_step = P.ts + uint(s); \
		ulong m = my_prb_mask; \
		while (m) { \
			uint p = uint(ctz(m)); m &= (m - 1ul); \
			if (probes[p].x == uint(xs)) { \
				device float* rec = reinterpret_cast<device float*>(probes[p].records_addr); \
				float val = (probes[p].comp == 0u) ? vn0 : ((probes[p].comp == 1u) ? vn1 : vn2); \
				rec[t_step % probes[p].length] = val; \
			} \
		} \
	} \
	float iold0 = ip0, iold1 = ip1, iold2 = ip2; \
	ip0 = i0; ip1 = i1; ip2 = i2; \
	float vprev0 = vp0, vprev1 = vp1, vprev2 = vp2; \
	vp0 = vn0; vp1 = vn1; vp2 = vn2; \
	shV0[ty][tz] = vprev0; shV2[ty][tz] = vprev2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float vx_yp1 = can_yp1 ? shV0[ty + 1][tz] : vprev0; \
	float vz_yp1 = can_yp1 ? shV2[ty + 1][tz] : vprev2; \
	float vx_zp1 = simd_shuffle_down(vprev0, 1); \
	float vy_zp1 = simd_shuffle_down(vprev1, 1); \
	if (!can_zp1) { vx_zp1 = vprev0; vy_zp1 = vprev1; } \
	if (xs - 1 >= 0 && xs - 1 < int(P.nx - 1) && y_ltN && z_ltN) { \
		float d0 = ((vprev2 - vz_yp1) - vprev1) + vy_zp1; \
		float d1 = ((vprev0 - vx_zp1) - vprev2) + vn2; \
		float d2 = ((vprev1 - vn1)    - vprev0) + vx_yp1; \
		device const WF_BranchlessCombo& cbi = combosI[pkI >> 16]; \
		i0 = cbi.vv0 * iold0 + (cbi.m0 * (gxi0 * gyz_i0)) * d0; \
		i1 = cbi.vv1 * iold1 + (cbi.m1 * (gxi1 * gyz_i1)) * d1; \
		i2 = cbi.vv2 * iold2 + (cbi.m2 * (gxi2 * gyz_i2)) * d2; \
	} else { \
		i0 = iold0; i1 = iold1; i2 = iold2; \
	} \
	if (my_exc_i_mask && xs - 1 >= 0 && xs - 1 < int(P.nx)) { \
		uint t_step = P.ts + uint(s); \
		ulong m = my_exc_i_mask; \
		while (m) { \
			uint e = uint(ctz(m)); m &= (m - 1ul); \
			if (excites[e].x == uint(xs - 1)) { \
				float di = wf_eval_excite(excites[e], t_step); \
				if (excites[e].comp == 3u) i0 += di; \
				else if (excites[e].comp == 4u) i1 += di; \
				else i2 += di; \
			} \
		} \
	} \
	v0 = vprev0; v1 = vprev1; v2 = vprev2; \
}

#define DEFINE_WF_BRANCHLESS_EXC_KERNEL(NAME, KVAL, STAGES_CODE) \
kernel void NAME(device const float* Vin [[buffer(0)]], \
                 device const float* Iin [[buffer(1)]], \
                 device float* Vout [[buffer(2)]], \
                 device float* Iout [[buffer(3)]], \
                 constant WF_Params& P [[buffer(4)]], \
                 device const WF_Tile* tiles [[buffer(5)]], \
                 constant float* g_axes [[buffer(6)]], \
                 device const ushort* idxV [[buffer(7)]], \
                 device const ushort* idxI [[buffer(8)]], \
                 device const WF_BranchlessCombo* combosV [[buffer(9)]], \
                 device const WF_BranchlessCombo* combosI [[buffer(10)]], \
                 constant WF_Excite* excites [[buffer(11)]], \
                 constant WF_Probe* probes [[buffer(12)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], \
                 uint3 tid [[thread_position_in_threadgroup]]) \
{ \
	constexpr uint TZ = 32, TY = 32, K = KVAL; \
	threadgroup float shI0[TY][TZ], shI2[TY][TZ], shV0[TY][TZ], shV2[TY][TZ]; \
	const WF_Tile T = tiles[tgid.x]; \
	const uint tz = tid.x, ty = tid.y; \
	const int z = int(T.z0) + int(tz) - int(K); \
	const int y = int(T.y0) + int(ty) - int(K); \
	const int x_core_start = int(T.x0), x_core_end = int(T.x1); \
	const int x_load_start = max(0, x_core_start - int(K)); \
	const int x_load_end   = min(int(P.nx), x_core_end + int(K)); \
	const bool valid = (z >= 0 && z < int(P.nz) && y >= 0 && y < int(P.ny)); \
	const bool own_yz = valid && (tz >= K && tz < TZ - K) && (ty >= K && ty < TY - K) \
	                    && (z >= int(T.z0) && z < int(T.z1)) && (y >= int(T.y0) && y < int(T.y1)); \
	const uint sy = P.nz, sx = P.ny * P.nz, sN = P.nx * sx; \
	const uint cy = uint(clamp(y, 0, int(P.ny - 1))); \
	const uint cz = uint(clamp(z, 0, int(P.nz - 1))); \
	const uint base_yz = cy * sy + cz; \
	const bool can_ym1 = (ty > 0 && y > 0), can_yp1 = (ty + 1 < TY && y < int(P.ny - 1)); \
	const bool can_zm1 = (tz > 0 && z > 0), can_zp1 = (tz + 1 < TZ && z < int(P.nz - 1)); \
	const bool y_ltN = (y < int(P.ny - 1)), z_ltN = (z < int(P.nz - 1)); \
	ulong my_exc_v_mask = 0ul, my_exc_i_mask = 0ul, my_prb_mask = 0ul; \
	if ((T.has_exc & 1u) && valid) { \
		for (uint e = 0; e < P.num_exc; ++e) { \
			if (excites[e].y == uint(y) && excites[e].z == uint(z)) { \
				if (excites[e].comp < 3u) my_exc_v_mask |= (1ul << e); \
				else my_exc_i_mask |= (1ul << e); \
			} \
		} \
	} \
	if ((T.has_exc & 2u) && own_yz) { \
		for (uint p = 0; p < P.num_probes; ++p) { \
			if (probes[p].y == uint(y) && probes[p].z == uint(z)) \
				my_prb_mask |= (1ul << p); \
		} \
	} \
	constant float* gxv = g_axes; \
	constant float* gyv = gxv + 3 * P.nx; \
	constant float* gzv = gyv + 3 * P.ny; \
	constant float* gxi = gzv + 3 * P.nz; \
	constant float* gyi = gxi + 3 * P.nx; \
	constant float* gzi = gyi + 3 * P.ny; \
	const float gyz_v0 = gyv[cy] * gzv[cz]; \
	const float gyz_v1 = gyv[P.ny + cy] * gzv[P.nz + cz]; \
	const float gyz_v2 = gyv[2*P.ny + cy] * gzv[2*P.nz + cz]; \
	const float gyz_i0 = gyi[cy] * gzi[cz]; \
	const float gyz_i1 = gyi[P.ny + cy] * gzi[P.nz + cz]; \
	const float gyz_i2 = gyi[2*P.ny + cy] * gzi[2*P.nz + cz]; \
	float vp0_0=0, vp1_0=0, vp2_0=0, ip0_0=0, ip1_0=0, ip2_0=0; \
	float vp0_1=0, vp1_1=0, vp2_1=0, ip0_1=0, ip1_1=0, ip2_1=0; \
	float vp0_2=0, vp1_2=0, vp2_2=0, ip0_2=0, ip1_2=0, ip2_2=0; \
	float vp0_3=0, vp1_3=0, vp2_3=0, ip0_3=0, ip1_3=0, ip2_3=0; \
	uint pk0 = 0, pk1 = 0, pk2 = 0, pk3 = 0, pk4 = 0; \
	for (int x = x_load_start; x < x_load_end + int(K); ++x) { \
		float v0 = 0, v1 = 0, v2 = 0, i0 = 0, i1 = 0, i2 = 0; \
		pk4 = pk3; pk3 = pk2; pk2 = pk1; pk1 = pk0; \
		if (x < int(P.nx) && valid) { \
			uint idx = uint(x) * sx + base_yz; \
			v0 = Vin[idx]; v1 = Vin[sN + idx]; v2 = Vin[2*sN + idx]; \
			i0 = Iin[idx]; i1 = Iin[sN + idx]; i2 = Iin[2*sN + idx]; \
			pk0 = uint(idxV[idx]) | (uint(idxI[idx]) << 16); \
		} else { \
			pk0 = 0; \
		} \
		uint cx0 = uint(clamp(x,     0, int(P.nx - 1))); \
		uint cx1 = uint(clamp(x - 1, 0, int(P.nx - 1))); \
		uint cx2 = uint(clamp(x - 2, 0, int(P.nx - 1))); \
		uint cx3 = uint(clamp(x - 3, 0, int(P.nx - 1))); \
		uint cx4 = uint(clamp(x - 4, 0, int(P.nx - 1))); \
		(void)cx2; (void)cx3; (void)cx4; (void)pk3; (void)pk4; \
		(void)vp0_2; (void)vp1_2; (void)vp2_2; (void)ip0_2; (void)ip1_2; (void)ip2_2; \
		(void)vp0_3; (void)vp1_3; (void)vp2_3; (void)ip0_3; (void)ip1_3; (void)ip2_3; \
		STAGES_CODE \
		int x_out = x - int(K); \
		if (x_out >= x_core_start && x_out < x_core_end && own_yz) { \
			uint idx = uint(x_out) * sx + base_yz; \
			Vout[idx] = v0; Vout[sN + idx] = v1; Vout[2*sN + idx] = v2; \
			Iout[idx] = i0; Iout[sN + idx] = i1; Iout[2*sN + idx] = i2; \
		} \
	} \
}

DEFINE_WF_BRANCHLESS_EXC_KERNEL(wf_branchless_exc_k2, 2,
	WF_STAGE_BRANCHLESS_EXC(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, pk0, pk1, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_BRANCHLESS_EXC(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, pk1, pk2, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
)

DEFINE_WF_BRANCHLESS_EXC_KERNEL(wf_branchless_exc_k3, 3,
	WF_STAGE_BRANCHLESS_EXC(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, pk0, pk1, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_BRANCHLESS_EXC(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, pk1, pk2, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
	WF_STAGE_BRANCHLESS_EXC(2, vp0_2, vp1_2, vp2_2, ip0_2, ip1_2, ip2_2, pk2, pk3, gxv[cx2], gxv[P.nx+cx2], gxv[2*P.nx+cx2], gxi[cx3], gxi[P.nx+cx3], gxi[2*P.nx+cx3])
)

DEFINE_WF_BRANCHLESS_EXC_KERNEL(wf_branchless_exc_k4, 4,
	WF_STAGE_BRANCHLESS_EXC(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, pk0, pk1, gxv[cx0], gxv[P.nx+cx0], gxv[2*P.nx+cx0], gxi[cx1], gxi[P.nx+cx1], gxi[2*P.nx+cx1])
	WF_STAGE_BRANCHLESS_EXC(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, pk1, pk2, gxv[cx1], gxv[P.nx+cx1], gxv[2*P.nx+cx1], gxi[cx2], gxi[P.nx+cx2], gxi[2*P.nx+cx2])
	WF_STAGE_BRANCHLESS_EXC(2, vp0_2, vp1_2, vp2_2, ip0_2, ip1_2, ip2_2, pk2, pk3, gxv[cx2], gxv[P.nx+cx2], gxv[2*P.nx+cx2], gxi[cx3], gxi[P.nx+cx3], gxi[2*P.nx+cx3])
	WF_STAGE_BRANCHLESS_EXC(3, vp0_3, vp1_3, vp2_3, ip0_3, ip1_3, ip2_3, pk3, pk4, gxv[cx3], gxv[P.nx+cx3], gxv[2*P.nx+cx3], gxi[cx4], gxi[P.nx+cx4], gxi[2*P.nx+cx4])
)

// Tier 2: Disjoint Stateful UPML Wavefront (K=2, 3) - ZERO micro-bricks, ZERO full-grid copies!
// Handles CM_LOSSLESS, CM_LOSSY, CM_ZERO, CM_SKIP, CM_UPML, CM_UPML_PROFILE + inline bitmask excites/probes.
inline float wf_upml_comp(device const CM_Combo& cb, constant CM_Field& F, int n, uint line, uint z,
                          float x_val, float curl, thread float& fl)
{
	const uchar cls = cb.cls[n];
	if (cls == CM_SKIP) return x_val;
	if (cls == CM_ZERO) return 0.0f;
	const float a = cb.m[n] * F.gxy[n][line];
	const float gf = F.gz[n][z];
	if (cls == CM_LOSSLESS) return x_val + a * gf * curl;
	if (cls == CM_LOSSY) return cb.vv[n] * x_val + a * gf * curl;
	const CM_Comp c = cb.c[n];
	if (cls == CM_UPML) {
		const float Fn = cb.vv[n] * fl + a * gf * curl;
		const float out = c.uvv * x_val - c.ufo * fl + c.ufn * Fn;
		fl = Fn;
		return out;
	}
	const int p = c.p0 + int(z);
	const float Fn = F.profile[1][p] * fl + a * F.profile[0][p] * gf * curl;
	const float out = F.profile[2][p] * x_val - F.profile[3][p] * fl + F.profile[4][p] * Fn;
	fl = Fn;
	return out;
}

#define WF_STAGE_UPML(s, vp0, vp1, vp2, ip0, ip1, ip2, svp0, svp1, svp2, sip0, sip1, sip2, pkV, pkI) \
{ \
	int xs = x - s; \
	shI0[ty][tz] = i0; shI2[ty][tz] = i2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float ix_ym1 = can_ym1 ? shI0[ty - 1][tz] : i0; \
	float iz_ym1 = can_ym1 ? shI2[ty - 1][tz] : i2; \
	float ix_zm1 = simd_shuffle_up(i0, 1); \
	float iy_zm1 = simd_shuffle_up(i1, 1); \
	if (!can_zm1) { ix_zm1 = i0; iy_zm1 = i1; } \
	float iy_xm1 = (xs > 0) ? ip1 : i1; \
	float iz_xm1 = (xs > 0) ? ip2 : i2; \
	float c0 = ((i2 - iz_ym1) - i1) + iy_zm1; \
	float c1 = ((i0 - ix_zm1) - i2) + iz_xm1; \
	float c2 = ((i1 - iy_xm1) - i0) + ix_ym1; \
	float vn0 = v0, vn1 = v1, vn2 = v2; \
	if (xs >= 0 && xs < int(P.nx) && valid) { \
		uint lineV = uint(xs) * P.ny + cy; \
		device const CM_Combo& cbv = FV.combos[pkV & 0xFFFFu]; \
		if (cbv.state & CM_LOSSLESS3) { \
			vn0 = v0 + (cbv.m[0] * FV.gxy[0][lineV]) * gzv0 * c0; \
			vn1 = v1 + (cbv.m[1] * FV.gxy[1][lineV]) * gzv1 * c1; \
			vn2 = v2 + (cbv.m[2] * FV.gxy[2][lineV]) * gzv2 * c2; \
		} else { \
			vn0 = wf_upml_comp(cbv, FV, 0, lineV, cz, v0, c0, sv0); \
			vn1 = wf_upml_comp(cbv, FV, 1, lineV, cz, v1, c1, sv1); \
			vn2 = wf_upml_comp(cbv, FV, 2, lineV, cz, v2, c2, sv2); \
		} \
		if (my_exc_v_mask) { \
			uint t_step = P.ts + uint(s); \
			ulong m = my_exc_v_mask; \
			while (m) { \
				uint e = uint(ctz(m)); m &= (m - 1ul); \
				if (excites[e].x == uint(xs)) { \
					float dv = wf_eval_excite(excites[e], t_step); \
					if (excites[e].comp == 0u) vn0 += dv; \
					else if (excites[e].comp == 1u) vn1 += dv; \
					else vn2 += dv; \
				} \
			} \
		} \
		if (my_prb_mask && xs >= x_core_start && xs < x_core_end) { \
			uint t_step = P.ts + uint(s); \
			ulong m = my_prb_mask; \
			while (m) { \
				uint p = uint(ctz(m)); m &= (m - 1ul); \
				if (probes[p].x == uint(xs)) { \
					device float* rec = reinterpret_cast<device float*>(probes[p].records_addr); \
					float val = (probes[p].comp == 0u) ? vn0 : ((probes[p].comp == 1u) ? vn1 : vn2); \
					rec[t_step % probes[p].length] = val; \
				} \
			} \
		} \
	} \
	float iold0 = ip0, iold1 = ip1, iold2 = ip2; \
	ip0 = i0; ip1 = i1; ip2 = i2; \
	float siold0 = sip0, siold1 = sip1, siold2 = sip2; \
	sip0 = si0; sip1 = si1; sip2 = si2; \
	float vprev0 = vp0, vprev1 = vp1, vprev2 = vp2; \
	vp0 = vn0; vp1 = vn1; vp2 = vn2; \
	float svprev0 = svp0, svprev1 = svp1, svprev2 = svp2; \
	svp0 = sv0; svp1 = sv1; svp2 = sv2; \
	shV0[ty][tz] = vprev0; shV2[ty][tz] = vprev2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float vx_yp1 = can_yp1 ? shV0[ty + 1][tz] : vprev0; \
	float vz_yp1 = can_yp1 ? shV2[ty + 1][tz] : vprev2; \
	float vx_zp1 = simd_shuffle_down(vprev0, 1); \
	float vy_zp1 = simd_shuffle_down(vprev1, 1); \
	if (!can_zp1) { vx_zp1 = vprev0; vy_zp1 = vprev1; } \
	if (xs - 1 >= 0 && xs - 1 < int(P.nx - 1) && y_ltN && z_ltN && valid) { \
		float d0 = ((vprev2 - vz_yp1) - vprev1) + vy_zp1; \
		float d1 = ((vprev0 - vx_zp1) - vprev2) + vn2; \
		float d2 = ((vprev1 - vn1)    - vprev0) + vx_yp1; \
		uint lineI = uint(xs - 1) * P.ny + cy; \
		device const CM_Combo& cbi = FI.combos[pkI >> 16]; \
		if (cbi.state & CM_LOSSLESS3) { \
			i0 = iold0 + (cbi.m[0] * FI.gxy[0][lineI]) * gzi0 * d0; \
			i1 = iold1 + (cbi.m[1] * FI.gxy[1][lineI]) * gzi1 * d1; \
			i2 = iold2 + (cbi.m[2] * FI.gxy[2][lineI]) * gzi2 * d2; \
		} else { \
			i0 = wf_upml_comp(cbi, FI, 0, lineI, cz, iold0, d0, siold0); \
			i1 = wf_upml_comp(cbi, FI, 1, lineI, cz, iold1, d1, siold1); \
			i2 = wf_upml_comp(cbi, FI, 2, lineI, cz, iold2, d2, siold2); \
		} \
	} else { \
		i0 = iold0; i1 = iold1; i2 = iold2; \
	} \
	if (my_exc_i_mask && xs - 1 >= 0 && xs - 1 < int(P.nx)) { \
		uint t_step = P.ts + uint(s); \
		ulong m = my_exc_i_mask; \
		while (m) { \
			uint e = uint(ctz(m)); m &= (m - 1ul); \
			if (excites[e].x == uint(xs - 1)) { \
				float di = wf_eval_excite(excites[e], t_step); \
				if (excites[e].comp == 3u) i0 += di; \
				else if (excites[e].comp == 4u) i1 += di; \
				else i2 += di; \
			} \
		} \
	} \
	v0 = vprev0; v1 = vprev1; v2 = vprev2; \
	sv0 = svprev0; sv1 = svprev1; sv2 = svprev2; \
	si0 = siold0; si1 = siold1; si2 = siold2; \
}

#define DEFINE_WF_UPML_KERNEL(NAME, KVAL, PKOUT, STAGES_CODE) \
kernel void NAME(device const float* Vin [[buffer(0)]], \
                 device const float* Iin [[buffer(1)]], \
                 device float* Vout [[buffer(2)]], \
                 device float* Iout [[buffer(3)]], \
                 constant WF_Params& P [[buffer(4)]], \
                 device const WF_Tile* tiles [[buffer(5)]], \
                 device const ushort* idxV [[buffer(6)]], \
                 device const ushort* idxI [[buffer(7)]], \
                 constant CM_Field& FV [[buffer(8)]], \
                 constant CM_Field& FI [[buffer(9)]], \
                 device const float* stateV_in [[buffer(10)]], \
                 device const float* stateI_in [[buffer(11)]], \
                 device float* stateV_out [[buffer(12)]], \
                 device float* stateI_out [[buffer(13)]], \
                 constant WF_Excite* excites [[buffer(14)]], \
                 constant WF_Probe* probes [[buffer(15)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], \
                 uint3 tid [[thread_position_in_threadgroup]]) \
{ \
	constexpr uint TZ = 32, TY = 32, K = KVAL; \
	threadgroup float shI0[TY][TZ], shI2[TY][TZ], shV0[TY][TZ], shV2[TY][TZ]; \
	const WF_Tile T = tiles[tgid.x]; \
	const uint tz = tid.x, ty = tid.y; \
	const int z = int(T.z0) + int(tz) - int(K); \
	const int y = int(T.y0) + int(ty) - int(K); \
	const int x_core_start = int(T.x0), x_core_end = int(T.x1); \
	const int x_load_start = max(0, x_core_start - int(K)); \
	const int x_load_end   = min(int(P.nx), x_core_end + int(K)); \
	const bool valid = (z >= 0 && z < int(P.nz) && y >= 0 && y < int(P.ny)); \
	const bool own_yz = valid && (tz >= K && tz < TZ - K) && (ty >= K && ty < TY - K) \
	                    && (z >= int(T.z0) && z < int(T.z1)) && (y >= int(T.y0) && y < int(T.y1)); \
	const uint sy = P.nz, sx = P.ny * P.nz, sN = P.nx * sx; \
	const uint cy = uint(clamp(y, 0, int(P.ny - 1))); \
	const uint cz = uint(clamp(z, 0, int(P.nz - 1))); \
	const uint base_yz = cy * sy + cz; \
	const bool can_ym1 = (ty > 0 && y > 0), can_yp1 = (ty + 1 < TY && y < int(P.ny - 1)); \
	const bool can_zm1 = (tz > 0 && z > 0), can_zp1 = (tz + 1 < TZ && z < int(P.nz - 1)); \
	const bool y_ltN = (y < int(P.ny - 1)), z_ltN = (z < int(P.nz - 1)); \
	const float gzv0 = FV.gz[0][cz], gzv1 = FV.gz[1][cz], gzv2 = FV.gz[2][cz]; \
	const float gzi0 = FI.gz[0][cz], gzi1 = FI.gz[1][cz], gzi2 = FI.gz[2][cz]; \
	ulong my_exc_v_mask = 0ul, my_exc_i_mask = 0ul, my_prb_mask = 0ul; \
	if ((T.has_exc & 1u) && valid) { \
		for (uint e = 0; e < P.num_exc; ++e) { \
			if (excites[e].y == uint(y) && excites[e].z == uint(z)) { \
				if (excites[e].comp < 3u) my_exc_v_mask |= (1ul << e); \
				else my_exc_i_mask |= (1ul << e); \
			} \
		} \
	} \
	if ((T.has_exc & 2u) && own_yz) { \
		for (uint p = 0; p < P.num_probes; ++p) { \
			if (probes[p].y == uint(y) && probes[p].z == uint(z)) \
				my_prb_mask |= (1ul << p); \
		} \
	} \
	float vp0_0=0, vp1_0=0, vp2_0=0, ip0_0=0, ip1_0=0, ip2_0=0; \
	float vp0_1=0, vp1_1=0, vp2_1=0, ip0_1=0, ip1_1=0, ip2_1=0; \
	float vp0_2=0, vp1_2=0, vp2_2=0, ip0_2=0, ip1_2=0, ip2_2=0; \
	float svp0_0=0, svp1_0=0, svp2_0=0, sip0_0=0, sip1_0=0, sip2_0=0; \
	float svp0_1=0, svp1_1=0, svp2_1=0, sip0_1=0, sip1_1=0, sip2_1=0; \
	float svp0_2=0, svp1_2=0, svp2_2=0, sip0_2=0, sip1_2=0, sip2_2=0; \
	uint pk0 = 0, pk1 = 0, pk2 = 0, pk3 = 0; \
	for (int x = x_load_start; x < x_load_end + int(K); ++x) { \
		float v0 = 0, v1 = 0, v2 = 0, i0 = 0, i1 = 0, i2 = 0; \
		float sv0 = 0, sv1 = 0, sv2 = 0, si0 = 0, si1 = 0, si2 = 0; \
		pk3 = pk2; pk2 = pk1; pk1 = pk0; \
		if (x < int(P.nx) && valid) { \
			uint idx = uint(x) * sx + base_yz; \
			v0 = Vin[idx]; v1 = Vin[sN + idx]; v2 = Vin[2*sN + idx]; \
			i0 = Iin[idx]; i1 = Iin[sN + idx]; i2 = Iin[2*sN + idx]; \
			uint iv = uint(idxV[idx]), ii = uint(idxI[idx]); \
			pk0 = iv | (ii << 16); \
			device const CM_Combo& cbv = FV.combos[iv]; \
			if (cbv.state & CM_STATE) { \
				uint sl = FV.slot[idx]; ulong ns = FV.numSlots; \
				if (cbv.cls[0]==CM_UPML || cbv.cls[0]==CM_UPML_PROFILE) sv0 = stateV_in[ulong(cbv.c[0].state)*ns + sl]; \
				if (cbv.cls[1]==CM_UPML || cbv.cls[1]==CM_UPML_PROFILE) sv1 = stateV_in[ulong(cbv.c[1].state)*ns + sl]; \
				if (cbv.cls[2]==CM_UPML || cbv.cls[2]==CM_UPML_PROFILE) sv2 = stateV_in[ulong(cbv.c[2].state)*ns + sl]; \
			} \
			device const CM_Combo& cbi = FI.combos[ii]; \
			if (cbi.state & CM_STATE) { \
				uint sl = FI.slot[idx]; ulong ns = FI.numSlots; \
				if (cbi.cls[0]==CM_UPML || cbi.cls[0]==CM_UPML_PROFILE) si0 = stateI_in[ulong(cbi.c[0].state)*ns + sl]; \
				if (cbi.cls[1]==CM_UPML || cbi.cls[1]==CM_UPML_PROFILE) si1 = stateI_in[ulong(cbi.c[1].state)*ns + sl]; \
				if (cbi.cls[2]==CM_UPML || cbi.cls[2]==CM_UPML_PROFILE) si2 = stateI_in[ulong(cbi.c[2].state)*ns + sl]; \
			} \
		} else { \
			pk0 = 0; \
		} \
		(void)vp0_2; (void)vp1_2; (void)vp2_2; (void)ip0_2; (void)ip1_2; (void)ip2_2; \
		(void)svp0_2; (void)svp1_2; (void)svp2_2; (void)sip0_2; (void)sip1_2; (void)sip2_2; (void)pk3; \
		STAGES_CODE \
		int x_out = x - int(K); \
		if (x_out >= x_core_start && x_out < x_core_end && own_yz) { \
			uint idx = uint(x_out) * sx + base_yz; \
			Vout[idx] = v0; Vout[sN + idx] = v1; Vout[2*sN + idx] = v2; \
			Iout[idx] = i0; Iout[sN + idx] = i1; Iout[2*sN + idx] = i2; \
			device const CM_Combo& cbv_o = FV.combos[PKOUT & 0xFFFFu]; \
			if (cbv_o.state & CM_STATE) { \
				uint sl = FV.slot[idx]; ulong ns = FV.numSlots; \
				if (cbv_o.cls[0]==CM_UPML || cbv_o.cls[0]==CM_UPML_PROFILE) stateV_out[ulong(cbv_o.c[0].state)*ns + sl] = sv0; \
				if (cbv_o.cls[1]==CM_UPML || cbv_o.cls[1]==CM_UPML_PROFILE) stateV_out[ulong(cbv_o.c[1].state)*ns + sl] = sv1; \
				if (cbv_o.cls[2]==CM_UPML || cbv_o.cls[2]==CM_UPML_PROFILE) stateV_out[ulong(cbv_o.c[2].state)*ns + sl] = sv2; \
			} \
			device const CM_Combo& cbi_o = FI.combos[PKOUT >> 16]; \
			if (cbi_o.state & CM_STATE) { \
				uint sl = FI.slot[idx]; ulong ns = FI.numSlots; \
				if (cbi_o.cls[0]==CM_UPML || cbi_o.cls[0]==CM_UPML_PROFILE) stateI_out[ulong(cbi_o.c[0].state)*ns + sl] = si0; \
				if (cbi_o.cls[1]==CM_UPML || cbi_o.cls[1]==CM_UPML_PROFILE) stateI_out[ulong(cbi_o.c[1].state)*ns + sl] = si1; \
				if (cbi_o.cls[2]==CM_UPML || cbi_o.cls[2]==CM_UPML_PROFILE) stateI_out[ulong(cbi_o.c[2].state)*ns + sl] = si2; \
			} \
		} \
	} \
}

DEFINE_WF_UPML_KERNEL(wf_upml_k2, 2, pk2,
	WF_STAGE_UPML(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, svp0_0, svp1_0, svp2_0, sip0_0, sip1_0, sip2_0, pk0, pk1)
	WF_STAGE_UPML(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, svp0_1, svp1_1, svp2_1, sip0_1, sip1_1, sip2_1, pk1, pk2)
)

DEFINE_WF_UPML_KERNEL(wf_upml_k3, 3, pk3,
	WF_STAGE_UPML(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, svp0_0, svp1_0, svp2_0, sip0_0, sip1_0, sip2_0, pk0, pk1)
	WF_STAGE_UPML(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, svp0_1, svp1_1, svp2_1, sip0_1, sip1_1, sip2_1, pk1, pk2)
	WF_STAGE_UPML(2, vp0_2, vp1_2, vp2_2, ip0_2, ip1_2, ip2_2, svp0_2, svp1_2, svp2_2, sip0_2, sip1_2, sip2_2, pk2, pk3)
)

// Tier 3: Disjoint General Stateful Dispersive + UPML Wavefront (K=2, up to 6 state floats on V, 3 on I)
inline float wf_disp_comp(device const CM_Combo& cb, constant CM_Field& F, int n, uint line, uint z,
                          float x_val, float curl, thread float* sv)
{
	const uchar cls = cb.cls[n];
	if (cls == CM_SKIP) return x_val;
	if (cls == CM_ZERO) return 0.0f;
	const float a = cb.m[n] * F.gxy[n][line];
	const float gf = F.gz[n][z];
	if (cls == CM_LOSSLESS) return x_val + a * gf * curl;
	if (cls == CM_LOSSY) return cb.vv[n] * x_val + a * gf * curl;
	const CM_Comp c = cb.c[n];
	if (cls == CM_UPML) {
		const float fl = sv[c.state];
		const float Fn = cb.vv[n] * fl + a * gf * curl;
		sv[c.state] = Fn;
		return c.uvv * x_val - c.ufo * fl + c.ufn * Fn;
	}
	if (cls == CM_UPML_PROFILE) {
		const int p = c.p0 + int(z);
		const float fl = sv[c.state];
		const float Fn = F.profile[1][p] * fl + a * F.profile[0][p] * gf * curl;
		sv[c.state] = Fn;
		return F.profile[2][p] * x_val - F.profile[3][p] * fl + F.profile[4][p] * Fn;
	}
	// CM_DISP: bit-exact to cm_apply_component()
	device const CM_Pole* P = F.poles + c.p0;
	device const CM_Pole* D = P + c.nl;
	uint j = c.state;
	float X0 = x_val;
	for (uint p = 0; p < c.nl; ++p) {
		uint oJ = j++;
		if (P[p].k_lor != 0.0f) {
			uint oL = j++;
			float l = sv[oL] + P[p].k_lor * sv[oJ];
			float jn = sv[oJ] * P[p].k_int + P[p].k_ext * (X0 - l);
			sv[oL] = l;
			sv[oJ] = jn;
		} else {
			sv[oJ] = sv[oJ] * P[p].k_int + P[p].k_ext * X0;
		}
	}
	const uint jd = j;
	float pre = 0.0f;
	for (uint p = 0; p < c.nd; ++p) {
		float w = D[p].k_int * sv[jd + p] + D[p].k_ext * X0;
		pre += w - sv[jd + p];
		sv[jd + p] = w;
	}
	X0 = cb.vv[n] * X0 + a * gf * curl;
	if (c.nd > 0) {
		X0 = X0 - pre;
		X0 = X0 - c.share * X0;
		for (uint p = 0; p < c.nd; ++p)
			sv[jd + p] += D[p].k_ext * X0;
	}
	j = c.state;
	for (uint p = 0; p < c.nl; ++p) {
		X0 -= sv[j];
		j += (P[p].k_lor != 0.0f) ? 2u : 1u;
	}
	return X0;
}

#define WF_STAGE_DISP(s, vp0, vp1, vp2, ip0, ip1, ip2, svp, sip0, sip1, sip2, pkV, pkI) \
{ \
	int xs = x - s; \
	shI0[ty][tz] = i0; shI2[ty][tz] = i2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float ix_ym1 = can_ym1 ? shI0[ty - 1][tz] : i0; \
	float iz_ym1 = can_ym1 ? shI2[ty - 1][tz] : i2; \
	float ix_zm1 = simd_shuffle_up(i0, 1); \
	float iy_zm1 = simd_shuffle_up(i1, 1); \
	if (!can_zm1) { ix_zm1 = i0; iy_zm1 = i1; } \
	float iy_xm1 = (xs > 0) ? ip1 : i1; \
	float iz_xm1 = (xs > 0) ? ip2 : i2; \
	float c0 = ((i2 - iz_ym1) - i1) + iy_zm1; \
	float c1 = ((i0 - ix_zm1) - i2) + iz_xm1; \
	float c2 = ((i1 - iy_xm1) - i0) + ix_ym1; \
	float vn0 = v0, vn1 = v1, vn2 = v2; \
	if (xs >= 0 && xs < int(P.nx) && valid) { \
		uint lineV = uint(xs) * P.ny + cy; \
		device const CM_Combo& cbv = FV.combos[pkV & 0xFFFFu]; \
		if (cbv.state & CM_LOSSLESS3) { \
			vn0 = v0 + (cbv.m[0] * FV.gxy[0][lineV]) * gzv0 * c0; \
			vn1 = v1 + (cbv.m[1] * FV.gxy[1][lineV]) * gzv1 * c1; \
			vn2 = v2 + (cbv.m[2] * FV.gxy[2][lineV]) * gzv2 * c2; \
		} else { \
			vn0 = wf_disp_comp(cbv, FV, 0, lineV, cz, v0, c0, sv); \
			vn1 = wf_disp_comp(cbv, FV, 1, lineV, cz, v1, c1, sv); \
			vn2 = wf_disp_comp(cbv, FV, 2, lineV, cz, v2, c2, sv); \
		} \
		if (my_exc_v_mask) { \
			uint t_step = P.ts + uint(s); \
			ulong m = my_exc_v_mask; \
			while (m) { \
				uint e = uint(ctz(m)); m &= (m - 1ul); \
				if (excites[e].x == uint(xs)) { \
					float dv = wf_eval_excite(excites[e], t_step); \
					if (excites[e].comp == 0u) vn0 += dv; \
					else if (excites[e].comp == 1u) vn1 += dv; \
					else vn2 += dv; \
				} \
			} \
		} \
		if (my_prb_mask && xs >= x_core_start && xs < x_core_end) { \
			uint t_step = P.ts + uint(s); \
			ulong m = my_prb_mask; \
			while (m) { \
				uint p = uint(ctz(m)); m &= (m - 1ul); \
				if (probes[p].x == uint(xs)) { \
					device float* rec = reinterpret_cast<device float*>(probes[p].records_addr); \
					float val = (probes[p].comp == 0u) ? vn0 : ((probes[p].comp == 1u) ? vn1 : vn2); \
					rec[t_step % probes[p].length] = val; \
				} \
			} \
		} \
	} \
	float iold0 = ip0, iold1 = ip1, iold2 = ip2; \
	ip0 = i0; ip1 = i1; ip2 = i2; \
	float siold0 = sip0, siold1 = sip1, siold2 = sip2; \
	sip0 = si0; sip1 = si1; sip2 = si2; \
	float vprev0 = vp0, vprev1 = vp1, vprev2 = vp2; \
	vp0 = vn0; vp1 = vn1; vp2 = vn2; \
	float svprev[6]; \
	for (uint j = 0; j < 6u; ++j) { svprev[j] = svp[j]; svp[j] = sv[j]; } \
	shV0[ty][tz] = vprev0; shV2[ty][tz] = vprev2; \
	threadgroup_barrier(mem_flags::mem_threadgroup); \
	float vx_yp1 = can_yp1 ? shV0[ty + 1][tz] : vprev0; \
	float vz_yp1 = can_yp1 ? shV2[ty + 1][tz] : vprev2; \
	float vx_zp1 = simd_shuffle_down(vprev0, 1); \
	float vy_zp1 = simd_shuffle_down(vprev1, 1); \
	if (!can_zp1) { vx_zp1 = vprev0; vy_zp1 = vprev1; } \
	if (xs - 1 >= 0 && xs - 1 < int(P.nx - 1) && y_ltN && z_ltN && valid) { \
		float d0 = ((vprev2 - vz_yp1) - vprev1) + vy_zp1; \
		float d1 = ((vprev0 - vx_zp1) - vprev2) + vn2; \
		float d2 = ((vprev1 - vn1)    - vprev0) + vx_yp1; \
		uint lineI = uint(xs - 1) * P.ny + cy; \
		device const CM_Combo& cbi = FI.combos[pkI >> 16]; \
		if (cbi.state & CM_LOSSLESS3) { \
			i0 = iold0 + (cbi.m[0] * FI.gxy[0][lineI]) * gzi0 * d0; \
			i1 = iold1 + (cbi.m[1] * FI.gxy[1][lineI]) * gzi1 * d1; \
			i2 = iold2 + (cbi.m[2] * FI.gxy[2][lineI]) * gzi2 * d2; \
		} else { \
			i0 = wf_upml_comp(cbi, FI, 0, lineI, cz, iold0, d0, siold0); \
			i1 = wf_upml_comp(cbi, FI, 1, lineI, cz, iold1, d1, siold1); \
			i2 = wf_upml_comp(cbi, FI, 2, lineI, cz, iold2, d2, siold2); \
		} \
	} else { \
		i0 = iold0; i1 = iold1; i2 = iold2; \
	} \
	if (my_exc_i_mask && xs - 1 >= 0 && xs - 1 < int(P.nx)) { \
		uint t_step = P.ts + uint(s); \
		ulong m = my_exc_i_mask; \
		while (m) { \
			uint e = uint(ctz(m)); m &= (m - 1ul); \
			if (excites[e].x == uint(xs - 1)) { \
				float di = wf_eval_excite(excites[e], t_step); \
				if (excites[e].comp == 3u) i0 += di; \
				else if (excites[e].comp == 4u) i1 += di; \
				else i2 += di; \
			} \
		} \
	} \
	v0 = vprev0; v1 = vprev1; v2 = vprev2; \
	for (uint j = 0; j < 6u; ++j) sv[j] = svprev[j]; \
	si0 = siold0; si1 = siold1; si2 = siold2; \
}

kernel void wf_disp_k2(device const float* Vin [[buffer(0)]],
                       device const float* Iin [[buffer(1)]],
                       device float* Vout [[buffer(2)]],
                       device float* Iout [[buffer(3)]],
                       constant WF_Params& P [[buffer(4)]],
                       device const WF_Tile* tiles [[buffer(5)]],
                       device const ushort* idxV [[buffer(6)]],
                       device const ushort* idxI [[buffer(7)]],
                       constant CM_Field& FV [[buffer(8)]],
                       constant CM_Field& FI [[buffer(9)]],
                       device const float* stateV_in [[buffer(10)]],
                       device const float* stateI_in [[buffer(11)]],
                       device float* stateV_out [[buffer(12)]],
                       device float* stateI_out [[buffer(13)]],
                       constant WF_Excite* excites [[buffer(14)]],
                       constant WF_Probe* probes [[buffer(15)]],
                       constant uint& slotFloatsV [[buffer(16)]],
                       uint3 tgid [[threadgroup_position_in_grid]],
                       uint3 tid [[thread_position_in_threadgroup]])
{
	constexpr uint TZ = 32, TY = 32, K = 2;
	threadgroup float shI0[TY][TZ], shI2[TY][TZ], shV0[TY][TZ], shV2[TY][TZ];
	const WF_Tile T = tiles[tgid.x];
	const uint tz = tid.x, ty = tid.y;
	const int z = int(T.z0) + int(tz) - int(K);
	const int y = int(T.y0) + int(ty) - int(K);
	const int x_core_start = int(T.x0), x_core_end = int(T.x1);
	const int x_load_start = max(0, x_core_start - int(K));
	const int x_load_end   = min(int(P.nx), x_core_end + int(K));
	const bool valid = (z >= 0 && z < int(P.nz) && y >= 0 && y < int(P.ny));
	const bool own_yz = valid && (tz >= K && tz < TZ - K) && (ty >= K && ty < TY - K)
	                    && (z >= int(T.z0) && z < int(T.z1)) && (y >= int(T.y0) && y < int(T.y1));
	const uint sy = P.nz, sx = P.ny * P.nz, sN = P.nx * sx;
	const uint cy = uint(clamp(y, 0, int(P.ny - 1)));
	const uint cz = uint(clamp(z, 0, int(P.nz - 1)));
	const uint base_yz = cy * sy + cz;
	const bool can_ym1 = (ty > 0 && y > 0), can_yp1 = (ty + 1 < TY && y < int(P.ny - 1));
	const bool can_zm1 = (tz > 0 && z > 0), can_zp1 = (tz + 1 < TZ && z < int(P.nz - 1));
	const bool y_ltN = (y < int(P.ny - 1)), z_ltN = (z < int(P.nz - 1));
	const float gzv0 = FV.gz[0][cz], gzv1 = FV.gz[1][cz], gzv2 = FV.gz[2][cz];
	const float gzi0 = FI.gz[0][cz], gzi1 = FI.gz[1][cz], gzi2 = FI.gz[2][cz];
	ulong my_exc_v_mask = 0ul, my_exc_i_mask = 0ul, my_prb_mask = 0ul;
	if ((T.has_exc & 1u) && valid) {
		for (uint e = 0; e < P.num_exc; ++e) {
			if (excites[e].y == uint(y) && excites[e].z == uint(z)) {
				if (excites[e].comp < 3u) my_exc_v_mask |= (1ul << e);
				else my_exc_i_mask |= (1ul << e);
			}
		}
	}
	if ((T.has_exc & 2u) && own_yz) {
		for (uint p = 0; p < P.num_probes; ++p) {
			if (probes[p].y == uint(y) && probes[p].z == uint(z))
				my_prb_mask |= (1ul << p);
		}
	}
	float vp0_0=0, vp1_0=0, vp2_0=0, ip0_0=0, ip1_0=0, ip2_0=0;
	float vp0_1=0, vp1_1=0, vp2_1=0, ip0_1=0, ip1_1=0, ip2_1=0;
	float svp0[6] = {0,0,0,0,0,0}, svp1[6] = {0,0,0,0,0,0};
	float sip0_0=0, sip1_0=0, sip2_0=0, sip0_1=0, sip1_1=0, sip2_1=0;
	uint pk0 = 0, pk1 = 0, pk2 = 0;
	for (int x = x_load_start; x < x_load_end + int(K); ++x) {
		float v0 = 0, v1 = 0, v2 = 0, i0 = 0, i1 = 0, i2 = 0;
		float sv[6] = {0,0,0,0,0,0};
		float si0 = 0, si1 = 0, si2 = 0;
		pk2 = pk1; pk1 = pk0;
		if (x < int(P.nx) && valid) {
			uint idx = uint(x) * sx + base_yz;
			v0 = Vin[idx]; v1 = Vin[sN + idx]; v2 = Vin[2*sN + idx];
			i0 = Iin[idx]; i1 = Iin[sN + idx]; i2 = Iin[2*sN + idx];
			uint iv = uint(idxV[idx]), ii = uint(idxI[idx]);
			pk0 = iv | (ii << 16);
			device const CM_Combo& cbv = FV.combos[iv];
			if (cbv.state & CM_STATE) {
				uint sl = FV.slot[idx]; ulong ns = FV.numSlots;
				for (uint j = 0; j < slotFloatsV; ++j)
					sv[j] = stateV_in[ulong(j)*ns + sl];
			}
			device const CM_Combo& cbi = FI.combos[ii];
			if (cbi.state & CM_STATE) {
				uint sl = FI.slot[idx]; ulong ns = FI.numSlots;
				if (cbi.cls[0]==CM_UPML || cbi.cls[0]==CM_UPML_PROFILE) si0 = stateI_in[ulong(cbi.c[0].state)*ns + sl];
				if (cbi.cls[1]==CM_UPML || cbi.cls[1]==CM_UPML_PROFILE) si1 = stateI_in[ulong(cbi.c[1].state)*ns + sl];
				if (cbi.cls[2]==CM_UPML || cbi.cls[2]==CM_UPML_PROFILE) si2 = stateI_in[ulong(cbi.c[2].state)*ns + sl];
			}
		} else {
			pk0 = 0;
		}
		WF_STAGE_DISP(0, vp0_0, vp1_0, vp2_0, ip0_0, ip1_0, ip2_0, svp0, sip0_0, sip1_0, sip2_0, pk0, pk1)
		WF_STAGE_DISP(1, vp0_1, vp1_1, vp2_1, ip0_1, ip1_1, ip2_1, svp1, sip0_1, sip1_1, sip2_1, pk1, pk2)
		int x_out = x - int(K);
		if (x_out >= x_core_start && x_out < x_core_end && own_yz) {
			uint idx = uint(x_out) * sx + base_yz;
			Vout[idx] = v0; Vout[sN + idx] = v1; Vout[2*sN + idx] = v2;
			Iout[idx] = i0; Iout[sN + idx] = i1; Iout[2*sN + idx] = i2;
			device const CM_Combo& cbv_o = FV.combos[pk2 & 0xFFFFu];
			if (cbv_o.state & CM_STATE) {
				uint sl = FV.slot[idx]; ulong ns = FV.numSlots;
				for (uint j = 0; j < slotFloatsV; ++j)
					stateV_out[ulong(j)*ns + sl] = sv[j];
			}
			device const CM_Combo& cbi_o = FI.combos[pk2 >> 16];
			if (cbi_o.state & CM_STATE) {
				uint sl = FI.slot[idx]; ulong ns = FI.numSlots;
				if (cbi_o.cls[0]==CM_UPML || cbi_o.cls[0]==CM_UPML_PROFILE) stateI_out[ulong(cbi_o.c[0].state)*ns + sl] = si0;
				if (cbi_o.cls[1]==CM_UPML || cbi_o.cls[1]==CM_UPML_PROFILE) stateI_out[ulong(cbi_o.c[1].state)*ns + sl] = si1;
				if (cbi_o.cls[2]==CM_UPML || cbi_o.cls[2]==CM_UPML_PROFILE) stateI_out[ulong(cbi_o.c[2].state)*ns + sl] = si2;
			}
		}
	}
}
