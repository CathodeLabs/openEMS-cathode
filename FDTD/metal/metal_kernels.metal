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
// Multi-step 2.5D Wavefront Temporal Blocking Kernels (K = 4)
// =========================================================================

struct WF_BranchlessCombo
{
	float vv0, vv1, vv2;
	float m0, m1, m2;
};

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

// Tier 0: Pure Uniform/Graded Lossless Wavefront (K=2, 3, 4; ZERO index/combo reads, ZERO branches!)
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

// Step B kernels for hybrid stateful models (UPML / Dispersive): 1 TG of (8,8,8)=512 threads per 8x8x8 micro-brick!
kernel void wf_bricks_volt16(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]], device const ushort* index [[buffer(2)]],
                             constant CM_Field& field [[buffer(3)]], constant CM_Grid& G [[buffer(4)]], device const WF_MicroBrick* bricks [[buffer(5)]],
                             uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]])
{
	const WF_MicroBrick b = bricks[tgid.x];
	const uint z = b.z0 + tid.x, y = b.y0 + tid.y, x = b.x0 + tid.z;
	if (z >= b.z1 || y >= b.y1 || x >= b.x1) return;
	const CM_Field F = field;
	cm_update_voltages<ushort, uint>(X, Y, index, F, G.nx, G.ny, G.nz, x, y, z);
}

kernel void wf_bricks_curr16(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]], device const ushort* index [[buffer(2)]],
                             constant CM_Field& field [[buffer(3)]], constant CM_Grid& G [[buffer(4)]], device const WF_MicroBrick* bricks [[buffer(5)]],
                             uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]])
{
	const WF_MicroBrick b = bricks[tgid.x];
	const uint z = b.z0 + tid.x, y = b.y0 + tid.y, x = b.x0 + tid.z;
	if (z >= b.z1 || y >= b.y1 || x >= b.x1) return;
	const CM_Field F = field;
	cm_update_currents<ushort, uint>(X, Y, index, F, G.nx, G.ny, G.nz, x, y, z);
}

kernel void wf_copy_bricks(device const float* Vin [[buffer(0)]], device const float* Iin [[buffer(1)]],
                           device float* Vout [[buffer(2)]], device float* Iout [[buffer(3)]],
                           constant CM_Grid& G [[buffer(4)]], device const WF_MicroBrick* bricks [[buffer(5)]],
                           uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]])
{
	const WF_MicroBrick b = bricks[tgid.x];
	const uint z = b.z0 + tid.x, y = b.y0 + tid.y, x = b.x0 + tid.z;
	if (z >= b.z1 || y >= b.y1 || x >= b.x1) return;
	const uint sN = G.nx * G.ny * G.nz;
	const uint i = (x * G.ny + y) * G.nz + z;
	Vout[i] = Vin[i]; Vout[sN + i] = Vin[sN + i]; Vout[2*sN + i] = Vin[2*sN + i];
	Iout[i] = Iin[i]; Iout[sN + i] = Iin[sN + i]; Iout[2*sN + i] = Iin[2*sN + i];
}

kernel void wf_apply_excites_step(device float* field [[buffer(0)]], constant WF_Excite* excites [[buffer(1)]],
                                  constant CM_Grid& G [[buffer(2)]], constant uint2& info [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]])
{
	// Single-thread sequential loop for <= 64 excites to preserve exact shared-edge order
	if (gid > 0) return;
	const uint ts = info.x, count = info.y;
	const ulong sN = (ulong)G.nx * G.ny * G.nz;
	for (uint n = 0; n < count; ++n)
	{
		const uint c = excites[n].comp % 3u;
		const ulong i = (ulong)c * sN + ((ulong)excites[n].x * G.ny + excites[n].y) * G.nz + excites[n].z;
		field[i] += wf_eval_excite(excites[n], ts);
	}
}

kernel void wf_record_probes_step(device const float* volt [[buffer(0)]], constant WF_Probe* probes [[buffer(1)]],
                                  constant CM_Grid& G [[buffer(2)]], constant uint2& info [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]])
{
	const uint ts = info.x, count = info.y;
	if (gid >= count) return;
	const ulong sN = (ulong)G.nx * G.ny * G.nz;
	const ulong i = (ulong)probes[gid].comp * sN + ((ulong)probes[gid].x * G.ny + probes[gid].y) * G.nz + probes[gid].z;
	device float* rec = reinterpret_cast<device float*>(probes[gid].records_addr);
	rec[ts % probes[gid].length] = volt[i];
}
