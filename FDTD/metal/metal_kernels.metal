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

// Compact 20-byte AoS UPML z-profile entry (replaces 5 separate profile[0..4] arrays!)
struct WF_Prof
{
	float m, vv, uvv, ufo, ufn;
};

// Compact 40-byte UPML+stateless combo (replaces 112-byte CM_Combo; zero CM_DISP bloat!)
struct WF_UpmlCombo
{
	float vv0, vv1, vv2;
	float m0, m1, m2;
	int p0, p1, p2;
	uchar flags0, flags1, flags2, state; // flags: bit0=is_upml, bit1=is_profile, bits2..3=state_off
};

inline float wf_upml_v2_comp(const float vv, const float m, const int p0, const uchar flg,
                             device const WF_Prof* prof, const float gxy, const float gz,
                             const uint z, const float x_val, const float curl, thread float& fl)
{
	const float a = m * gxy;
	if (!(flg & 1u))
		return vv * x_val + (a * gz) * curl;
	const int p = p0 + ((flg & 2u) ? int(z) : 0);
	const WF_Prof pr = prof[p];
	const float Fn = pr.vv * fl + ((a * pr.m) * gz) * curl;
	const float out = pr.uvv * x_val - pr.ufo * fl + pr.ufn * Fn;
	fl = Fn;
	return out;
}

// The compact uniform-mesh path bakes the geometric factors and the z
// profiles into the node index. Bit 15 signals three UPML fluxes; the
// graded path packs z profiles per (combo, z) while keeping exact gxy/gz order.
struct PackedUpml
{
	float4 v0, v1, v2, v3;
};

struct PackedGraded
{
	float4 v0, v1, v2, v3, v4;
};

inline void packed_update(device float* X, device float* F, device const WF_UpmlCombo* table,
                          device const uint2* lineSlot, uint lineIdx, uint cz, uint slotSplit,
                          ushort id, ulong count, uint i, uint stride, float3 curl)
{
	device const PackedUpml& a = reinterpret_cast<device const PackedUpml*>(table)[id & 0x7fffu];
	const float4 r0 = a.v0;
	const float4 r1 = a.v1;
	const float3 x(X[i], X[i+stride], X[i+2*stride]);
	const float3 vv(r0.w, r1.x, r1.y);
	float3 result;
	if (id & 0x8000u)
	{
		const float4 r2 = a.v2;
		const float4 r3 = a.v3;
		const uint2 ls = lineSlot[lineIdx];
		const uint slot = ((cz < slotSplit) ? ls.x : ls.y) + cz;
		const float3 flux(F[slot], F[slot+count], F[slot+2*count]);
		const float3 fn = vv * flux + r0.xyz * curl;
		const float3 uvv(r1.z, r1.w, r2.x);
		const float3 ufo(r2.y, r2.z, r2.w);
		result = uvv * x - ufo * flux + r3.xyz * fn;
		F[slot] = fn.x;
		F[slot+count] = fn.y;
		F[slot+2*count] = fn.z;
	}
	else
		result = vv * x + r0.xyz * curl;
	X[i] = result.x;
	X[i+stride] = result.y;
	X[i+2*stride] = result.z;
}

inline void packed_graded_update(device float* X, device float* F, device const WF_UpmlCombo* table,
                                 device const uint2* lineSlot, uint lineIdx, uint cz, uint slotSplit,
                                 float3 gxy, float3 gz, ushort id, ulong count, uint i, uint stride, float3 curl)
{
	device const PackedGraded& a = reinterpret_cast<device const PackedGraded*>(table)[id & 0x7fffu];
	const float4 r0 = a.v0;
	const float4 r1 = a.v1;
	const float4 r2 = a.v2;
	const float3 x(X[i], X[i+stride], X[i+2*stride]);
	const float3 mg = r0.xyz * gxy;
	const float3 vv(r1.z, r1.w, r2.x);
	float3 result;
	if (id & 0x8000u)
	{
		const float4 r3 = a.v3;
		const float4 r4 = a.v4;
		const uint2 ls = lineSlot[lineIdx];
		const uint slot = ((cz < slotSplit) ? ls.x : ls.y) + cz;
		const float3 flux(F[slot], F[slot+count], F[slot+2*count]);
		const float3 pm(r0.w, r1.x, r1.y);
		const float3 fn = vv * flux + ((mg * pm) * gz) * curl;
		const float3 uvv(r2.y, r2.z, r2.w);
		const float3 ufo(r3.x, r3.y, r3.z);
		const float3 ufn(r3.w, r4.x, r4.y);
		result = uvv * x - ufo * flux + ufn * fn;
		F[slot] = fn.x;
		F[slot+count] = fn.y;
		F[slot+2*count] = fn.z;
	}
	else
		result = vv * x + (mg * gz) * curl;
	X[i] = result.x;
	X[i+stride] = result.y;
	X[i+2*stride] = result.z;
}

// X8-unrolled, Z-shuffle, zero-CM_DISP 3D UPML kernels. A row of a threadgroup may hold several
// SIMD groups: only the neighbors within a group come from the shuffle.
#define CM_UPML_BODY_V(GET_SLOT, PACK_MODE) \
	const uint z = B.z0 + gid.x, y = B.y0 + gid.y; \
	const uint x_start = B.x0 + gid.z * 8u; \
	const uint x_end = min(x_start + 8u, B.x1); \
	const bool act = (z < B.z1 && y < B.y1 && x_start < B.x1); \
	const uint sy = G.nz, sx = G.ny * G.nz, sN = G.nx * sx; \
	const uint cz = min(z, G.nz - 1u), cy = min(y, G.ny - 1u); \
	const uint base_yz = cy * sy + cz; \
	const uint dy = (cy > 0u) ? sy : 0u; \
	const uint dz = (cz > 0u) ? 1u : 0u; \
	const bool can_z_shuf = (lane > 0u && tid.x > 0u && cz > 0u); \
	const float gz0 = (PACK_MODE == 1) ? 0.0f : gz[cz]; \
	const float gz1 = (PACK_MODE == 1) ? 0.0f : gz[G.nz + cz]; \
	const float gz2 = (PACK_MODE == 1) ? 0.0f : gz[2u * G.nz + cz]; \
	float iy_prev = 0.0f, iz_prev = 0.0f; \
	if (act) \
	{ \
		const uint xp = (x_start > 0u) ? (x_start - 1u) : 0u; \
		const uint ip = xp * sx + base_yz; \
		iy_prev = I[sN + ip]; \
		iz_prev = I[2u * sN + ip]; \
	} \
	for (uint x = x_start; x < x_start + 8u; ++x) \
	{ \
		const bool a = act && (x < x_end); \
		const uint cx = min(x, G.nx - 1u); \
		const uint i = cx * sx + base_yz; \
		const float i0 = a ? I[i] : 0.0f; \
		const float i1 = a ? I[sN + i] : 0.0f; \
		float ix_zm1 = simd_shuffle_up(i0, 1); \
		float iy_zm1 = simd_shuffle_up(i1, 1); \
		if (a) \
		{ \
			if (!can_z_shuf) { ix_zm1 = I[i - dz]; iy_zm1 = I[sN + i - dz]; } \
			const float i2 = I[2u * sN + i]; \
			const float iy_xm1 = (x > 0u) ? iy_prev : i1; \
			const float iz_xm1 = (x > 0u) ? iz_prev : i2; \
			const float c0 = ((i2 - I[2u * sN + i - dy]) - i1) + iy_zm1; \
			const float c1 = ((i0 - ix_zm1) - i2) + iz_xm1; \
			const float c2 = ((i1 - iy_xm1) - i0) + I[i - dy]; \
			if (PACK_MODE == 1) \
			{ \
				packed_update(V, stateBuf, combos, lineSlot, cx * G.ny + cy, cz, slotSplit, index[i], numSlots, i, sN, float3(c0,c1,c2)); \
				iy_prev = i1; \
				iz_prev = i2; \
				continue; \
			} \
			const float4 gxy = gxyBuf[cx * G.ny + cy]; \
			if (PACK_MODE == 2) \
			{ \
				packed_graded_update(V, stateBuf, combos, lineSlot, cx * G.ny + cy, cz, slotSplit, gxy.xyz, float3(gz0,gz1,gz2), index[i], numSlots, i, sN, float3(c0,c1,c2)); \
				iy_prev = i1; \
				iz_prev = i2; \
				continue; \
			} \
			const float gxy0 = gxy.x, gxy1 = gxy.y, gxy2 = gxy.z; \
			device const WF_UpmlCombo& cb = combos[index[i]]; \
			if (!(cb.state & CM_STATE)) \
			{ \
				V[i]           = cb.vv0 * V[i]           + ((cb.m0 * gxy0) * gz0) * c0; \
				V[sN + i]      = cb.vv1 * V[sN + i]      + ((cb.m1 * gxy1) * gz1) * c1; \
				V[2u * sN + i] = cb.vv2 * V[2u * sN + i] + ((cb.m2 * gxy2) * gz2) * c2; \
			} \
			else if (cb.state & 4u) \
			{ \
				const uint sl = GET_SLOT; \
				{ \
					const WF_Prof pr = prof[cb.p0 + ((cb.flags0 & 2u) ? int(cz) : 0)]; \
					const float fl = stateBuf[sl]; \
					const float fn = pr.vv * fl + (((cb.m0 * gxy0) * pr.m) * gz0) * c0; \
					V[i] = pr.uvv * V[i] - pr.ufo * fl + pr.ufn * fn; \
					stateBuf[sl] = fn; \
				} \
				{ \
					const WF_Prof pr = prof[cb.p1 + ((cb.flags1 & 2u) ? int(cz) : 0)]; \
					const float fl = stateBuf[numSlots + sl]; \
					const float fn = pr.vv * fl + (((cb.m1 * gxy1) * pr.m) * gz1) * c1; \
					V[sN + i] = pr.uvv * V[sN + i] - pr.ufo * fl + pr.ufn * fn; \
					stateBuf[numSlots + sl] = fn; \
				} \
				{ \
					const WF_Prof pr = prof[cb.p2 + ((cb.flags2 & 2u) ? int(cz) : 0)]; \
					const float fl = stateBuf[2ul * numSlots + sl]; \
					const float fn = pr.vv * fl + (((cb.m2 * gxy2) * pr.m) * gz2) * c2; \
					V[2u * sN + i] = pr.uvv * V[2u * sN + i] - pr.ufo * fl + pr.ufn * fn; \
					stateBuf[2ul * numSlots + sl] = fn; \
				} \
			} \
			else \
			{ \
				const uint sl = GET_SLOT; \
				float f0 = (cb.flags0 & 1u) ? stateBuf[ulong((cb.flags0 >> 2) & 3u) * numSlots + sl] : 0.0f; \
				float f1 = (cb.flags1 & 1u) ? stateBuf[ulong((cb.flags1 >> 2) & 3u) * numSlots + sl] : 0.0f; \
				float f2 = (cb.flags2 & 1u) ? stateBuf[ulong((cb.flags2 >> 2) & 3u) * numSlots + sl] : 0.0f; \
				V[i]           = wf_upml_v2_comp(cb.vv0, cb.m0, cb.p0, cb.flags0, prof, gxy0, gz0, cz, V[i],           c0, f0); \
				V[sN + i]      = wf_upml_v2_comp(cb.vv1, cb.m1, cb.p1, cb.flags1, prof, gxy1, gz1, cz, V[sN + i],      c1, f1); \
				V[2u * sN + i] = wf_upml_v2_comp(cb.vv2, cb.m2, cb.p2, cb.flags2, prof, gxy2, gz2, cz, V[2u * sN + i], c2, f2); \
				if (cb.flags0 & 1u) stateBuf[ulong((cb.flags0 >> 2) & 3u) * numSlots + sl] = f0; \
				if (cb.flags1 & 1u) stateBuf[ulong((cb.flags1 >> 2) & 3u) * numSlots + sl] = f1; \
				if (cb.flags2 & 1u) stateBuf[ulong((cb.flags2 >> 2) & 3u) * numSlots + sl] = f2; \
			} \
			iy_prev = i1; \
			iz_prev = i2; \
		} \
	}

#define CM_UPML_BODY_I(GET_SLOT, PACK_MODE) \
	const uint z = B.z0 + gid.x, y = B.y0 + gid.y; \
	const uint z_lim = min(B.z1, G.nz - 1u); \
	const uint y_lim = min(B.y1, G.ny - 1u); \
	const uint x_lim = min(B.x1, G.nx - 1u); \
	const uint x_start = B.x0 + gid.z * 8u; \
	const uint x_end = min(x_start + 8u, x_lim); \
	const bool act = (z < z_lim && y < y_lim && x_start < x_end); \
	const uint sy = G.nz, sx = G.ny * G.nz, sN = G.nx * sx; \
	const uint cz = min(z, G.nz - 1u), cy = min(y, G.ny - 1u); \
	const uint base_yz = cy * sy + cz; \
	const bool can_z_shuf = (lane + 1u < lanes && tid.x + 1u < tgs.x && (z + 1u) < z_lim); \
	const float gz0 = (PACK_MODE == 1) ? 0.0f : gz[cz]; \
	const float gz1 = (PACK_MODE == 1) ? 0.0f : gz[G.nz + cz]; \
	const float gz2 = (PACK_MODE == 1) ? 0.0f : gz[2u * G.nz + cz]; \
	float vy_next = 0.0f, vz_next = 0.0f; \
	if (act) \
	{ \
		const uint ip = x_end * sx + base_yz; \
		vy_next = V[sN + ip]; \
		vz_next = V[2u * sN + ip]; \
	} \
	for (int s = 7; s >= 0; --s) \
	{ \
		const uint x = x_start + uint(s); \
		const bool a = act && (x < x_end); \
		const uint cx = min(x, G.nx - 1u); \
		const uint i = cx * sx + base_yz; \
		const float v0 = a ? V[i] : 0.0f; \
		const float v1 = a ? V[sN + i] : 0.0f; \
		float vx_zp1 = simd_shuffle_down(v0, 1); \
		float vy_zp1 = simd_shuffle_down(v1, 1); \
		if (a) \
		{ \
			if (!can_z_shuf) { vx_zp1 = V[i + 1u]; vy_zp1 = V[sN + i + 1u]; } \
			const float v2 = V[2u * sN + i]; \
			const float c0 = ((v2 - V[2u * sN + i + sy]) - v1) + vy_zp1; \
			const float c1 = ((v0 - vx_zp1) - v2) + vz_next; \
			const float c2 = ((v1 - vy_next) - v0) + V[i + sy]; \
			if (PACK_MODE == 1) \
			{ \
				packed_update(I, stateBuf, combos, lineSlot, cx * G.ny + cy, cz, slotSplit, index[i], numSlots, i, sN, float3(c0,c1,c2)); \
				vy_next = v1; \
				vz_next = v2; \
				continue; \
			} \
			const float4 gxy = gxyBuf[cx * G.ny + cy]; \
			if (PACK_MODE == 2) \
			{ \
				packed_graded_update(I, stateBuf, combos, lineSlot, cx * G.ny + cy, cz, slotSplit, gxy.xyz, float3(gz0,gz1,gz2), index[i], numSlots, i, sN, float3(c0,c1,c2)); \
				vy_next = v1; \
				vz_next = v2; \
				continue; \
			} \
			const float gxy0 = gxy.x, gxy1 = gxy.y, gxy2 = gxy.z; \
			device const WF_UpmlCombo& cb = combos[index[i]]; \
			if (!(cb.state & CM_STATE)) \
			{ \
				I[i]           = cb.vv0 * I[i]           + ((cb.m0 * gxy0) * gz0) * c0; \
				I[sN + i]      = cb.vv1 * I[sN + i]      + ((cb.m1 * gxy1) * gz1) * c1; \
				I[2u * sN + i] = cb.vv2 * I[2u * sN + i] + ((cb.m2 * gxy2) * gz2) * c2; \
			} \
			else if (cb.state & 4u) \
			{ \
				const uint sl = GET_SLOT; \
				{ \
					const WF_Prof pr = prof[cb.p0 + ((cb.flags0 & 2u) ? int(cz) : 0)]; \
					const float fl = stateBuf[sl]; \
					const float fn = pr.vv * fl + (((cb.m0 * gxy0) * pr.m) * gz0) * c0; \
					I[i] = pr.uvv * I[i] - pr.ufo * fl + pr.ufn * fn; \
					stateBuf[sl] = fn; \
				} \
				{ \
					const WF_Prof pr = prof[cb.p1 + ((cb.flags1 & 2u) ? int(cz) : 0)]; \
					const float fl = stateBuf[numSlots + sl]; \
					const float fn = pr.vv * fl + (((cb.m1 * gxy1) * pr.m) * gz1) * c1; \
					I[sN + i] = pr.uvv * I[sN + i] - pr.ufo * fl + pr.ufn * fn; \
					stateBuf[numSlots + sl] = fn; \
				} \
				{ \
					const WF_Prof pr = prof[cb.p2 + ((cb.flags2 & 2u) ? int(cz) : 0)]; \
					const float fl = stateBuf[2ul * numSlots + sl]; \
					const float fn = pr.vv * fl + (((cb.m2 * gxy2) * pr.m) * gz2) * c2; \
					I[2u * sN + i] = pr.uvv * I[2u * sN + i] - pr.ufo * fl + pr.ufn * fn; \
					stateBuf[2ul * numSlots + sl] = fn; \
				} \
			} \
			else \
			{ \
				const uint sl = GET_SLOT; \
				float f0 = (cb.flags0 & 1u) ? stateBuf[ulong((cb.flags0 >> 2) & 3u) * numSlots + sl] : 0.0f; \
				float f1 = (cb.flags1 & 1u) ? stateBuf[ulong((cb.flags1 >> 2) & 3u) * numSlots + sl] : 0.0f; \
				float f2 = (cb.flags2 & 1u) ? stateBuf[ulong((cb.flags2 >> 2) & 3u) * numSlots + sl] : 0.0f; \
				I[i]           = wf_upml_v2_comp(cb.vv0, cb.m0, cb.p0, cb.flags0, prof, gxy0, gz0, cz, I[i],           c0, f0); \
				I[sN + i]      = wf_upml_v2_comp(cb.vv1, cb.m1, cb.p1, cb.flags1, prof, gxy1, gz1, cz, I[sN + i],      c1, f1); \
				I[2u * sN + i] = wf_upml_v2_comp(cb.vv2, cb.m2, cb.p2, cb.flags2, prof, gxy2, gz2, cz, I[2u * sN + i], c2, f2); \
				if (cb.flags0 & 1u) stateBuf[ulong((cb.flags0 >> 2) & 3u) * numSlots + sl] = f0; \
				if (cb.flags1 & 1u) stateBuf[ulong((cb.flags1 >> 2) & 3u) * numSlots + sl] = f1; \
				if (cb.flags2 & 1u) stateBuf[ulong((cb.flags2 >> 2) & 3u) * numSlots + sl] = f2; \
			} \
			vy_next = v1; \
			vz_next = v2; \
		} \
	}

// The current updates bind their arguments from 13 on (METAL_CURRENTS_ARGS), except the grid and the box
kernel void cm_voltages16_upml_x4(device float* V [[buffer(0)]], device const float* I [[buffer(1)]],
                                  device const ushort* index [[buffer(2)]],
                                  constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                  device const WF_UpmlCombo* combos [[buffer(5)]],
                                  device const WF_Prof* prof [[buffer(6)]],
                                  device const uint* slotBuf [[buffer(7)]],
                                  device float* stateBuf [[buffer(8)]],
                                  device const float4* gxyBuf [[buffer(9)]],
                                  device const float* gz [[buffer(10)]],
                                  constant ulong& numSlots [[buffer(11)]],
                                  uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
                                  uint3 tgs [[threads_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]])
{
	device const uint2* lineSlot = nullptr;
	const uint slotSplit = 0u;
	(void)tgs;
	CM_UPML_BODY_V(slotBuf[i], 0)
}

kernel void cm_currents16_upml_x4(device float* I [[buffer(13)]], device const float* V [[buffer(14)]],
                                  device const ushort* index [[buffer(15)]],
                                  constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                  device const WF_UpmlCombo* combos [[buffer(18)]],
                                  device const WF_Prof* prof [[buffer(19)]],
                                  device const uint* slotBuf [[buffer(20)]],
                                  device float* stateBuf [[buffer(21)]],
                                  device const float4* gxyBuf [[buffer(22)]],
                                  device const float* gz [[buffer(23)]],
                                  constant ulong& numSlots [[buffer(24)]],
                                  uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
                                  uint3 tgs [[threads_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]])
{
	device const uint2* lineSlot = nullptr;
	const uint slotSplit = 0u;
	CM_UPML_BODY_I(slotBuf[i], 0)
}

kernel void cm_voltages16_upml_ls_x4(device float* V [[buffer(0)]], device const float* I [[buffer(1)]],
                                     device const ushort* index [[buffer(2)]],
                                     constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                     device const WF_UpmlCombo* combos [[buffer(5)]],
                                     device const WF_Prof* prof [[buffer(6)]],
                                     device const uint2* lineSlot [[buffer(7)]],
                                     device float* stateBuf [[buffer(8)]],
                                     device const float4* gxyBuf [[buffer(9)]],
                                     device const float* gz [[buffer(10)]],
                                     constant ulong& numSlots [[buffer(11)]],
                                     constant uint& slotSplit [[buffer(12)]],
                                     uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
                                     uint3 tgs [[threads_per_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]])
{
	(void)tgs;
	CM_UPML_BODY_V((((cz < slotSplit) ? lineSlot[cx * G.ny + cy].x : lineSlot[cx * G.ny + cy].y) + cz), 0)
}

kernel void cm_currents16_upml_ls_x4(device float* I [[buffer(13)]], device const float* V [[buffer(14)]],
                                     device const ushort* index [[buffer(15)]],
                                     constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                     device const WF_UpmlCombo* combos [[buffer(18)]],
                                     device const WF_Prof* prof [[buffer(19)]],
                                     device const uint2* lineSlot [[buffer(20)]],
                                     device float* stateBuf [[buffer(21)]],
                                     device const float4* gxyBuf [[buffer(22)]],
                                     device const float* gz [[buffer(23)]],
                                     constant ulong& numSlots [[buffer(24)]],
                                     constant uint& slotSplit [[buffer(25)]],
                                     uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
                                     uint3 tgs [[threads_per_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]])
{
	CM_UPML_BODY_I((((cz < slotSplit) ? lineSlot[cx * G.ny + cy].x : lineSlot[cx * G.ny + cy].y) + cz), 0)
}

kernel void packed_voltage(device float* V [[buffer(0)]], device const float* I [[buffer(1)]],
                           device const ushort* index [[buffer(2)]],
                           constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                           device const WF_UpmlCombo* combos [[buffer(5)]],
                           device const uint2* lineSlot [[buffer(7)]],
                           device float* stateBuf [[buffer(8)]],
                           constant ulong& numSlots [[buffer(11)]],
                           constant uint& slotSplit [[buffer(12)]],
                           uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
                           uint3 tgs [[threads_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]])
{
	device const WF_Prof* prof = nullptr;
	device const float4* gxyBuf = nullptr;
	device const float* gz = nullptr;
	(void)tgs; (void)prof; (void)gxyBuf; (void)gz;
	CM_UPML_BODY_V(0u, 1)
}

kernel void packed_current(device float* I [[buffer(13)]], device const float* V [[buffer(14)]],
                           device const ushort* index [[buffer(15)]],
                           constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                           device const WF_UpmlCombo* combos [[buffer(18)]],
                           device const uint2* lineSlot [[buffer(20)]],
                           device float* stateBuf [[buffer(21)]],
                           constant ulong& numSlots [[buffer(24)]],
                           constant uint& slotSplit [[buffer(25)]],
                           uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
                           uint3 tgs [[threads_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]])
{
	device const WF_Prof* prof = nullptr;
	device const float4* gxyBuf = nullptr;
	device const float* gz = nullptr;
	(void)prof; (void)gxyBuf; (void)gz;
	CM_UPML_BODY_I(0u, 1)
}

kernel void packed_graded_voltage(device float* V [[buffer(0)]], device const float* I [[buffer(1)]],
                                  device const ushort* index [[buffer(2)]],
                                  constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                  device const WF_UpmlCombo* combos [[buffer(5)]],
                                  device const uint2* lineSlot [[buffer(7)]],
                                  device float* stateBuf [[buffer(8)]],
                                  device const float4* gxyBuf [[buffer(9)]],
                                  device const float* gz [[buffer(10)]],
                                  constant ulong& numSlots [[buffer(11)]],
                                  constant uint& slotSplit [[buffer(12)]],
                                  uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
                                  uint3 tgs [[threads_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]])
{
	device const WF_Prof* prof = nullptr;
	(void)tgs; (void)prof;
	CM_UPML_BODY_V(0u, 2)
}

kernel void packed_graded_current(device float* I [[buffer(13)]], device const float* V [[buffer(14)]],
                                  device const ushort* index [[buffer(15)]],
                                  constant CM_Grid& G [[buffer(3)]], constant CM_Box& B [[buffer(4)]],
                                  device const WF_UpmlCombo* combos [[buffer(18)]],
                                  device const uint2* lineSlot [[buffer(20)]],
                                  device float* stateBuf [[buffer(21)]],
                                  device const float4* gxyBuf [[buffer(22)]],
                                  device const float* gz [[buffer(23)]],
                                  constant ulong& numSlots [[buffer(24)]],
                                  constant uint& slotSplit [[buffer(25)]],
                                  uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
                                  uint3 tgs [[threads_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]])
{
	device const WF_Prof* prof = nullptr;
	(void)prof;
	CM_UPML_BODY_I(0u, 2)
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
	uint exc_off, exc_cnt;
	uint prb_off, prb_cnt;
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
	ulong numSlotsV;
	ulong numSlotsI;
};

inline float wf_eval_excite(device const WF_Excite& e, uint ts)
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

#define WF_INIT_EXC_PRB \
	ulong my_exc_v_mask = 0ul, my_exc_i_mask = 0ul, my_prb_mask = 0ul; \
	bool my_exc_many = false, my_prb_many = false; \
	if (T.exc_cnt && valid) { \
		const uint n = T.exc_cnt; \
		if (n <= 64u) { \
			for (uint e = 0; e < n; ++e) { \
				const WF_Excite ex = excites[T.exc_off + e]; \
				if (ex.y == uint(y) && ex.z == uint(z)) { \
					if (ex.comp < 3u) my_exc_v_mask |= (1ul << e); \
					else my_exc_i_mask |= (1ul << e); \
				} \
			} \
		} else { \
			for (uint e = 0; e < n; ++e) { \
				const WF_Excite ex = excites[T.exc_off + e]; \
				if (ex.y == uint(y) && ex.z == uint(z)) { my_exc_many = true; break; } \
			} \
		} \
	} \
	if (T.prb_cnt && own_yz) { \
		const uint n = T.prb_cnt; \
		if (n <= 64u) { \
			for (uint p = 0; p < n; ++p) { \
				const WF_Probe pr = probes[T.prb_off + p]; \
				if (pr.y == uint(y) && pr.z == uint(z)) \
					my_prb_mask |= (1ul << p); \
			} \
		} else { \
			for (uint p = 0; p < n; ++p) { \
				const WF_Probe pr = probes[T.prb_off + p]; \
				if (pr.y == uint(y) && pr.z == uint(z)) { my_prb_many = true; break; } \
			} \
		} \
	}

#define WF_APPLY_EXC_V(s, xs, vn0, vn1, vn2) \
	if ((my_exc_v_mask || my_exc_many) && xs >= 0 && xs < int(P.nx)) { \
		const uint t_step = P.ts + uint(s); \
		if (my_exc_v_mask) { \
			ulong m = my_exc_v_mask; \
			while (m) { \
				uint e = uint(ctz(m)); m &= (m - 1ul); \
				device const WF_Excite& ex = excites[T.exc_off + e]; \
				if (ex.x == uint(xs)) { \
					float dv = wf_eval_excite(ex, t_step); \
					if (ex.comp == 0u) vn0 += dv; \
					else if (ex.comp == 1u) vn1 += dv; \
					else vn2 += dv; \
				} \
			} \
		} else { \
			for (uint e = 0; e < T.exc_cnt; ++e) { \
				device const WF_Excite& ex = excites[T.exc_off + e]; \
				if (ex.comp < 3u && ex.x == uint(xs) && ex.y == uint(y) && ex.z == uint(z)) { \
					float dv = wf_eval_excite(ex, t_step); \
					if (ex.comp == 0u) vn0 += dv; \
					else if (ex.comp == 1u) vn1 += dv; \
					else vn2 += dv; \
				} \
			} \
		} \
	}

#define WF_APPLY_PRB(s, xs, vn0, vn1, vn2) \
	if ((my_prb_mask || my_prb_many) && xs >= x_core_start && xs < x_core_end) { \
		const uint t_step = P.ts + uint(s); \
		if (my_prb_mask) { \
			ulong m = my_prb_mask; \
			while (m) { \
				uint p = uint(ctz(m)); m &= (m - 1ul); \
				device const WF_Probe& pr = probes[T.prb_off + p]; \
				if (pr.x == uint(xs)) { \
					device float* rec = reinterpret_cast<device float*>(pr.records_addr); \
					float val = (pr.comp == 0u) ? vn0 : ((pr.comp == 1u) ? vn1 : vn2); \
					rec[t_step % pr.length] = val; \
				} \
			} \
		} else { \
			for (uint p = 0; p < T.prb_cnt; ++p) { \
				device const WF_Probe& pr = probes[T.prb_off + p]; \
				if (pr.x == uint(xs) && pr.y == uint(y) && pr.z == uint(z)) { \
					device float* rec = reinterpret_cast<device float*>(pr.records_addr); \
					float val = (pr.comp == 0u) ? vn0 : ((pr.comp == 1u) ? vn1 : vn2); \
					rec[t_step % pr.length] = val; \
				} \
			} \
		} \
	}

#define WF_APPLY_EXC_I(s, xs, i0, i1, i2) \
	if ((my_exc_i_mask || my_exc_many) && xs - 1 >= 0 && xs - 1 < int(P.nx)) { \
		const uint t_step = P.ts + uint(s); \
		if (my_exc_i_mask) { \
			ulong m = my_exc_i_mask; \
			while (m) { \
				uint e = uint(ctz(m)); m &= (m - 1ul); \
				device const WF_Excite& ex = excites[T.exc_off + e]; \
				if (ex.x == uint(xs - 1)) { \
					float di = wf_eval_excite(ex, t_step); \
					if (ex.comp == 3u) i0 += di; \
					else if (ex.comp == 4u) i1 += di; \
					else i2 += di; \
				} \
			} \
		} else { \
			for (uint e = 0; e < T.exc_cnt; ++e) { \
				device const WF_Excite& ex = excites[T.exc_off + e]; \
				if (ex.comp >= 3u && ex.x == uint(xs - 1) && ex.y == uint(y) && ex.z == uint(z)) { \
					float di = wf_eval_excite(ex, t_step); \
					if (ex.comp == 3u) i0 += di; \
					else if (ex.comp == 4u) i1 += di; \
					else i2 += di; \
				} \
			} \
		} \
	}

// Tier 0: Single-Dispatch Uniform/Graded Lossless Wavefront (K=2, 3, 4)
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
	WF_APPLY_EXC_V(s, xs, vn0, vn1, vn2) \
	WF_APPLY_PRB(s, xs, vn0, vn1, vn2) \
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
	WF_APPLY_EXC_I(s, xs, i0, i1, i2) \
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
                 device const WF_Excite* excites [[buffer(7)]], \
                 device const WF_Probe* probes [[buffer(8)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], \
                 uint3 tid [[thread_position_in_threadgroup]]) \
{ \
	constexpr uint TZ = 32, TY = 32, K = KVAL; \
	threadgroup float shI0[TY][TZ], shI2[TY][TZ], shV0[TY][TZ], shV2[TY][TZ]; \
	const WF_Tile T = tiles[tgid.x]; \
	const uint tz = tid.x, ty = tid.y; \
	const int z_load_start = max(0, int(T.z0) - int(K)); \
	const int y_load_start = max(0, int(T.y0) - int(K)); \
	const int z = z_load_start + int(tz); \
	const int y = y_load_start + int(ty); \
	const int x_core_start = int(T.x0), x_core_end = int(T.x1); \
	const int x_load_start = max(0, x_core_start - int(K)); \
	const int x_load_end   = min(int(P.nx), x_core_end + int(K)); \
	const bool valid = (z >= 0 && z < int(P.nz) && y >= 0 && y < int(P.ny)); \
	const bool own_yz = valid && (z >= int(T.z0) && z < int(T.z1)) && (y >= int(T.y0) && y < int(T.y1)); \
	const uint sy = P.nz, sx = P.ny * P.nz, sN = P.nx * sx; \
	const uint cy = uint(clamp(y, 0, int(P.ny - 1))); \
	const uint cz = uint(clamp(z, 0, int(P.nz - 1))); \
	const uint base_yz = cy * sy + cz; \
	const bool can_ym1 = (ty > 0 && y > 0), can_yp1 = (ty + 1 < TY && y < int(P.ny - 1)); \
	const bool can_zm1 = (tz > 0 && z > 0), can_zp1 = (tz + 1 < TZ && z < int(P.nz - 1)); \
	const bool y_ltN = (y < int(P.ny - 1)), z_ltN = (z < int(P.nz - 1)); \
	WF_INIT_EXC_PRB \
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
	const int z_load_start = max(0, int(T.z0) - int(K)); \
	const int y_load_start = max(0, int(T.y0) - int(K)); \
	const int z = z_load_start + int(tz); \
	const int y = y_load_start + int(ty); \
	const int x_core_start = int(T.x0), x_core_end = int(T.x1); \
	const int x_load_start = max(0, x_core_start - int(K)); \
	const int x_load_end   = min(int(P.nx), x_core_end + int(K)); \
	const bool valid = (z >= 0 && z < int(P.nz) && y >= 0 && y < int(P.ny)); \
	const bool own_yz = valid && (z >= int(T.z0) && z < int(T.z1)) && (y >= int(T.y0) && y < int(T.y1)); \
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
	WF_APPLY_EXC_V(s, xs, vn0, vn1, vn2) \
	WF_APPLY_PRB(s, xs, vn0, vn1, vn2) \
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
	WF_APPLY_EXC_I(s, xs, i0, i1, i2) \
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
                 device const WF_Excite* excites [[buffer(11)]], \
                 device const WF_Probe* probes [[buffer(12)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], \
                 uint3 tid [[thread_position_in_threadgroup]]) \
{ \
	constexpr uint TZ = 32, TY = 32, K = KVAL; \
	threadgroup float shI0[TY][TZ], shI2[TY][TZ], shV0[TY][TZ], shV2[TY][TZ]; \
	const WF_Tile T = tiles[tgid.x]; \
	const uint tz = tid.x, ty = tid.y; \
	const int z_load_start = max(0, int(T.z0) - int(K)); \
	const int y_load_start = max(0, int(T.y0) - int(K)); \
	const int z = z_load_start + int(tz); \
	const int y = y_load_start + int(ty); \
	const int x_core_start = int(T.x0), x_core_end = int(T.x1); \
	const int x_load_start = max(0, x_core_start - int(K)); \
	const int x_load_end   = min(int(P.nx), x_core_end + int(K)); \
	const bool valid = (z >= 0 && z < int(P.nz) && y >= 0 && y < int(P.ny)); \
	const bool own_yz = valid && (z >= int(T.z0) && z < int(T.z1)) && (y >= int(T.y0) && y < int(T.y1)); \
	const uint sy = P.nz, sx = P.ny * P.nz, sN = P.nx * sx; \
	const uint cy = uint(clamp(y, 0, int(P.ny - 1))); \
	const uint cz = uint(clamp(z, 0, int(P.nz - 1))); \
	const uint base_yz = cy * sy + cz; \
	const bool can_ym1 = (ty > 0 && y > 0), can_yp1 = (ty + 1 < TY && y < int(P.ny - 1)); \
	const bool can_zm1 = (tz > 0 && z > 0), can_zp1 = (tz + 1 < TZ && z < int(P.nz - 1)); \
	const bool y_ltN = (y < int(P.ny - 1)), z_ltN = (z < int(P.nz - 1)); \
	WF_INIT_EXC_PRB \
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

// Inline point excitation & probe micro-kernels for concurrent anti-diagonal SLC-parallelogram UPML execution
struct WF_SlcPointParams
{
	uint nx, ny, nz, ts;
	uint x0, x1, y0, y1;
	uint count, compBase;
};

kernel void wf_slc_exc(device float* F [[buffer(26)]],
                       device const WF_Excite* excites [[buffer(27)]],
                       constant WF_SlcPointParams& P [[buffer(28)]],
                       uint gid [[thread_position_in_grid]])
{
	if (gid > 0u) return;
	const uint sx = P.ny * P.nz, sN = P.nx * sx;
	for (uint e = 0; e < P.count; ++e)
	{
		device const WF_Excite& ex = excites[e];
		if (ex.x >= P.x0 && ex.x < P.x1 && ex.y >= P.y0 && ex.y < P.y1)
		{
			const uint c = ex.comp - P.compBase;
			const uint idx = (ex.x * P.ny + ex.y) * P.nz + ex.z;
			F[c * sN + idx] += wf_eval_excite(ex, P.ts);
		}
	}
}

kernel void wf_slc_prb(device const float* V [[buffer(26)]],
                       device const WF_Probe* probes [[buffer(27)]],
                       constant WF_SlcPointParams& P [[buffer(28)]],
                       uint gid [[thread_position_in_grid]])
{
	if (gid >= P.count) return;
	device const WF_Probe& pr = probes[gid];
	if (pr.x >= P.x0 && pr.x < P.x1 && pr.y >= P.y0 && pr.y < P.y1)
	{
		const uint sx = P.ny * P.nz, sN = P.nx * sx;
		const uint idx = (pr.x * P.ny + pr.y) * P.nz + pr.z;
		device float* rec = reinterpret_cast<device float*>(pr.records_addr);
		rec[P.ts % pr.length] = V[pr.comp * sN + idx];
	}
}
