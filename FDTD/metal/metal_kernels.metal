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
