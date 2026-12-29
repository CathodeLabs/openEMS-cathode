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

// The memory and the launches of the device extensions of every backend on the cell model
// (FDTD/gpu_ext.h): one kernel template runs any point operation of FDTD/kernels/ext_ops.h.

#include "hip_internal.h"
#include "FDTD/kernels/ext_ops.h"

template <typename Op>
__global__ void run_points(Op op, uint64_t begin, uint64_t end, CM_PointFilter f)
{
	const uint64_t n = begin + (uint64_t)blockIdx.x*blockDim.x + threadIdx.x;
	if (n<end)
		f.Apply(op, n);
}

template <typename Op>
static void Run(GPU_Backend_HIP::Impl* d, const char* name, const void* op, uint64_t begin, uint64_t end, const CM_PointFilter& f)
{
	const Op& o = *(const Op*)op;
	HIP_Launch(d, name, run_points<Op>, end-begin, 1, 1, o, begin, end, f);
}

void* GPU_Backend_HIP::DeviceAlloc(size_t bytes, const void* host)
{
	return d->Alloc<char>(bytes, (const char*)host);
}

void GPU_Backend_HIP::DeviceDownload(void* host, const void* dev, size_t bytes)
{
	HIP_Check(hipMemcpyAsync(host, dev, bytes, hipMemcpyDeviceToHost, d->Stream()), "download");
	d->Flush();
}

float* GPU_Backend_HIP::DeviceField(bool currents)
{
	return currents ? d->curr : d->volt;
}

#ifdef OPENEMS_HIP_AS_CUDA
// Reuse the ordinary point operations and their grouped/filtered launch paths.
// Only the time fields change relative to the block that was captured, \a shift timesteps ago.
__device__ __forceinline__ void Advance(Op_Excitation& op, unsigned int shift) {op.numTS += shift;}
__device__ __forceinline__ void Advance(Op_TFSF& op, unsigned int shift) {op.ts += shift;}
__device__ __forceinline__ void Advance(Op_SteadyState& op, unsigned int shift) {op.pos = ((uint64_t)op.pos + shift)%op.length;}
__device__ __forceinline__ void Advance(Op_LumpedRLC& op, unsigned int shift)
{
	for (shift%=3; shift>0; --shift)
	{
		// the oldest value of the rings is the next to be written
		float *Vd = op.Vd2, *J = op.J2;
		op.Vd2 = op.Vd1;
		op.Vd1 = op.Vd0;
		op.Vd0 = Vd;
		op.J2 = op.J1;
		op.J1 = op.J0;
		op.J0 = J;
	}
}

template <typename Op>
struct TimedPoint
{
	Op captured;
	const unsigned int* shift;

	CM_FN void operator()(uint64_t n) const
	{
		Op op = captured;
		Advance(op, *shift);
		op(n);
	}
};
#endif

void GPU_Backend_HIP::RunPoints(GPU_PointOp kind, const void* op, uint64_t begin, uint64_t end, const CM_PointFilter& filter)
{
	if (end<=begin)
		return;
#ifdef OPENEMS_HIP_AS_CUDA
	if (d->recording)
	{
		auto timed = [&](const auto& captured) {
			using Point = TimedPoint<std::decay_t<decltype(captured)>>;
			Point point{captured, d->timeShift};
			Run<Point>(d, "timed point", &point, begin, end, filter);
		};
		if (kind==GPU_OP_EXCITATION)
			return timed(*static_cast<const Op_Excitation*>(op));
		if (kind==GPU_OP_STEADY_STATE)
			return timed(*static_cast<const Op_SteadyState*>(op));
		if (kind==GPU_OP_TFSF)
			return timed(*static_cast<const Op_TFSF*>(op));
		if (kind==GPU_OP_LUMPED_RLC)
			return timed(*static_cast<const Op_LumpedRLC*>(op));
		// Time-independent operations use the ordinary kernels below.
	}
#endif
	switch (kind)
	{
#define RUN(K, T, name) case K: Run<T>(d, #name, op, begin, end, filter); break;
	CM_POINT_OPS(RUN)
#undef RUN
	}
}
