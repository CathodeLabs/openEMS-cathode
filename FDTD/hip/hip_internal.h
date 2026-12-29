/*
*	Copyright (C) 2026 Sean Mollet (sean@malmoset.com)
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

// HIP only: shared by the source files of the HIP backend

#ifndef HIP_INTERNAL_H
#define HIP_INTERNAL_H

#ifdef OPENEMS_HIP_AS_CUDA
#include "hip_cuda.h"
#else
#include <hip/hip_runtime.h>
#endif
#include "FDTD/kernels/cell_update.h"

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "gpu_backend_hip.h"

//! Grid size (number of mesh lines) as passed to the kernels
struct HIP_GridDim
{
	unsigned int nx, ny, nz;
};

//! The fields use the ArrayNIJK layout of the host:
//! index(n,x,y,z) = n*nx*ny*nz + x*ny*nz + y*nz + z
template<typename I = size_t>
__device__ __forceinline__ I nijk(const HIP_GridDim& N, unsigned int n, unsigned int x, unsigned int y, unsigned int z)
{
	return (((I)n*N.nx + x)*N.ny + y)*N.nz + z;
}

//! The raw values of a dump on the device, see Engine_GatherRegion: value e of component n is
//! the edge (n, lines[n][0][a], lines[n][1][b], lines[n][2][c]) with e = start[n] + (a*size[n][1] + b)*size[n][2] + c
struct HIP_GatherRegion
{
	const unsigned int* lines[3][3];
	unsigned int size[3][3];
	size_t start[3];
	size_t total;
};

__device__ __forceinline__ size_t region_field_index(const HIP_GatherRegion& R, const HIP_GridDim& N, size_t e)
{
	const int n = (e>=R.start[2]) ? 2 : ((e>=R.start[1]) ? 1 : 0);
	size_t l = e - R.start[n];
	const unsigned int c = l % R.size[n][2];
	l /= R.size[n][2];
	const unsigned int b = l % R.size[n][1];
	const unsigned int a = l / R.size[n][1];
	return nijk(N, n, R.lines[n][0][a], R.lines[n][1][b], R.lines[n][2][c]);
}


//! Throw a std::runtime_error if \a err is an error
void HIP_Check(hipError_t err, const char* what);

//! Only an out-of-memory error permits a fallback to the slower path.
bool HIP_CheckOptionalAlloc(hipError_t err, const char* what);

//! Device and work stream, shared by the backends of all grids of a simulation (see NewSubGridBackend())
struct HIP_Context
{
	int device;
	hipStream_t stream;
	hipStream_t copy_stream;   //!< downloads of field snapshots, overlapping the work (see GPU_Backend_HIP::SnapshotFields())
	std::string name;
	size_t cache_bytes = 0;      //!< the last-level cache, 0 unknown (see GPU_Backend_HIP::CacheBytes())
	std::string cache_source;

	HIP_Context();
	~HIP_Context();
};

#ifdef OPENEMS_HIP_AS_CUDA
//! What the kernels of one field read for the nodes whose components are all stateless or all UPML, nearly all of most models: a
//! few aligned loads in place of CM_Combo and the slot of each node (see PackModel() in hip_cell_model.hip)
struct CM_Packed
{
	const float4* head;      //!< per combination m[0..2] and the flags (as bits): CMP_STATELESS, CMP_UPML3, CMP_PROFILE<<n
	const float4* vv;        //!< per stateless combination the factors of the old values, and a bit (1<<n) for each ZERO component
	const int4* base;        //!< per combination the entry in coef and coef_m of each UPML component (of z = 0 with a profile)
	const float4* coef;      //!< vv, uvv, ufo, ufn: the profiles, then the constant ones
	const float* coef_m;     //!< the factor of m: the profiles, then 1
	const float4* gxy;       //!< CM_Field::gxy, interleaved
	const float4* gz;        //!< CM_Field::gz, interleaved
	const uint4* line;       //!< per (x, y), for the UPML nodes: the state slot of z=0, the first z after the gap, the nodes without state in it
	bool general;            //!< other nodes with state run cm_update_voltages() and cm_update_currents()
};
enum {CMP_STATELESS = 1, CMP_UPML3 = 2, CMP_PROFILE = 4};
#endif

//! State of one grid
struct GPU_Backend_HIP::Impl
{
	std::shared_ptr<HIP_Context> ctx;

#ifdef OPENEMS_HIP_AS_CUDA
	struct Recording {cudaGraphExec_t graph; unsigned int ts;};   //!< and the timestep it was captured at
	std::map<unsigned int, Recording> blocks;   //!< by their number of timesteps
	unsigned int* timeShift = nullptr;   //!< device scalar, written before each replay
	bool recording = false;
#endif

	HIP_GridDim dim;
	size_t numCells;    //!< nx*ny*nz, the field buffers hold 3*numCells values
	unsigned int max_grid_z = 65535;   //!< the most blocks of a launch along z (x lines of the main updates)

	float *volt, *curr;
	float2* energy;                      //!< per-line energy sums, see GPU_Backend_HIP::CalcFastEnergy()
	size_t energy_count;
	float2* energy_host;                 //!< page-locked
	//! Queue the energy sums of the nodes below \a L and their download
	void LaunchEnergy(const HIP_GridDim& L);
	//! Their totals, after the download
	void SumEnergy(const HIP_GridDim& L, double& E_energy, double& H_energy) const;
	//! The main updates on the cell model (see Init(), hip_cell_model.hip)
	bool cm_index16 = true;
	void* cm_index[2] = {NULL, NULL};
	CM_Field cm_field[2];
	size_t cm_state_size[2] = {0, 0};   //!< floats of cm_field[f].state
#ifdef OPENEMS_HIP_AS_CUDA
	CM_Packed cm_packed[2];
	bool cm_use_packed = false;         //!< the main updates run on cm_packed
#endif
	//! The fused step (see GPU_Backend_HIP::PrepareFused(), hip_cell_model.hip): blocks of TZ x TY threads, through XC lines along x
	struct Fused
	{
		unsigned int TZ = 0, TY = 0, XC = 0;
		float* volt = NULL;      //!< the second field buffers, NULL without the fused step
		float* curr = NULL;
		float* vstate = NULL;    //!< and of the state of the voltages
		uint32_t* late = NULL;   //!< bitmap of the late currents (GPU_Backend::PrepareFused()), NULL none
		uint64_t* list = NULL;   //!< and their list
		size_t count = 0;
	} fused;

	//! Field snapshots (see GPU_Backend_HIP::SnapshotFields()): the raw values the dumps read, copied on
	//! the device (gather_region) and downloaded on the copy stream into a page-locked host buffer
	//! while the next timesteps run
	std::vector<HIP_GatherRegion> snap_regions[2];   //!< of the voltages, of the currents
	std::vector<void*> snap_lines;    //!< device line tables of the regions
	size_t snap_nv, snap_n;           //!< number of raw voltages, of all raw values
	float* snap_dev;                  //!< the raw values
	float* snap_host;                 //!< the downloaded raw values
	struct SnapshotEvent
	{
		hipEvent_t event;
		SnapshotEvent() {HIP_Check(hipEventCreateWithFlags(&event, hipEventDisableTiming), "hipEventCreate");}
		~SnapshotEvent() {(void)hipEventDestroy(event);}
		SnapshotEvent(const SnapshotEvent&) = delete;
		SnapshotEvent& operator=(const SnapshotEvent&) = delete;
		operator hipEvent_t() const {return event;}
	};
	SnapshotEvent snap_evaluated;     //!< snap_dev is written
	SnapshotEvent snap_done;          //!< the download is done
	bool snap_taken;                  //!< a download from snap_dev was started
	void FreeSnapshots();

	//! Sums of weighted raw values (frequency domain dumps, see GPU_Backend_HIP::AddFieldDFT())
	struct FieldDFT
	{
		HIP_GatherRegion region;
		unsigned int count;   //!< number of sums per raw value
		bool currents;        //!< raw values of the currents, else of the voltages
		float2* sums;         //!< sum k of raw value e at [k*region.total + e]
	};
	//! Device copy of the line tables of \a region (one buffer, see TryAlloc()); NULL if out of memory
	void* UploadRegion(const Engine_GatherRegion& region, HIP_GatherRegion& dev);
	std::vector<FieldDFT> field_dfts;

	Impl();
	~Impl();

	hipStream_t Stream() const {return ctx->stream;}

	//! As Alloc(), but \a host must stay valid until the next Flush(): one wait for many buffers
	template <typename T>
	T* AllocAsync(size_t count, const T* host=NULL)
	{
		T* ptr = NULL;
		HIP_Check(hipMalloc(&ptr, std::max(count, (size_t)1)*sizeof(T)), "hipMalloc");
		Track(ptr);
		// on the work stream: it does not synchronize with the legacy default stream
		if (host && count)
			HIP_Check(hipMemcpyAsync(ptr, host, count*sizeof(T), hipMemcpyHostToDevice, Stream()), "hipMemcpy");
		else
			HIP_Check(hipMemsetAsync(ptr, 0, std::max(count, (size_t)1)*sizeof(T), Stream()), "hipMemset");
		return ptr;
	}

	//! Device buffer of \a count elements, initialized with \a host or zero; freed with this Impl
	template <typename T>
	T* Alloc(size_t count, const T* host=NULL)
	{
		T* ptr = AllocAsync(count, host);
		Flush();
		return ptr;
	}

	//! Uninitialized device buffer of \a count elements for an optional optimization, freed with
	//! this Impl or by Free(); NULL if the device memory is not sufficient
	template <typename T>
	T* TryAlloc(size_t count)
	{
		T* ptr = NULL;
		if (!HIP_CheckOptionalAlloc(hipMalloc(&ptr, std::max(count, (size_t)1)*sizeof(T)), "hipMalloc"))
			return NULL;
		Track(ptr);
		return ptr;
	}

	//! Free a buffer of Alloc() or TryAlloc() before this Impl
	void Free(void* ptr)
	{
		if (ptr==NULL)
			return;
		m_Allocations.erase(std::remove(m_Allocations.begin(), m_Allocations.end(), ptr), m_Allocations.end());
		(void)hipFree(ptr);
	}


	//! Wait until all work on the stream is done
	void Flush();

	//! Check for a kernel launch error
	void CheckLaunch(const char* kernel);

	//! Page-lock host memory (once) for fast transfers
	void PinHostMemory(void* ptr, size_t bytes);

	//! Launch geometry: one thread per (i,j,k), i fastest
	static dim3 Block(size_t ni, size_t nj);
	static dim3 Grid(dim3 block, size_t ni, size_t nj, size_t nk);

protected:
	void Track(void* ptr)
	{
		// Keep ownership if growing the allocation list throws.
		std::unique_ptr<void, decltype(&hipFree)> guard(ptr, hipFree);
		m_Allocations.push_back(ptr);
		guard.release();
	}

	std::vector<void*> m_Allocations;
	std::set<void*> m_Pinned;
};

//! Kernel timing for development (environment variable OPENEMS_HIP_KERNEL_TIMES=1): the
//! time of every launch, per kernel name, printed at exit. Waits for each kernel.
struct HIP_KernelTimes
{
	static bool Enabled();
	static void Begin(hipStream_t stream);
	static void End(hipStream_t stream, const char* name);
};

//! Launch \a kernel with one thread per (i,j,k) on the stream of \a d; the kernel checks its bounds
template <typename Kernel, typename... Args>
void HIP_Launch(GPU_Backend_HIP::Impl* d, const char* name, Kernel kernel, size_t ni, size_t nj, size_t nk, Args... args)
{
	if (ni==0 || nj==0 || nk==0)
		return;
	dim3 block = GPU_Backend_HIP::Impl::Block(ni, nj);
	const bool timed = HIP_KernelTimes::Enabled();
	if (timed)
		HIP_KernelTimes::Begin(d->Stream());
	kernel<<<GPU_Backend_HIP::Impl::Grid(block, ni, nj, nk), block, 0, d->Stream()>>>(args...);
	d->CheckLaunch(name);
	if (timed)
		HIP_KernelTimes::End(d->Stream(), name);
}

#endif // HIP_INTERNAL_H
