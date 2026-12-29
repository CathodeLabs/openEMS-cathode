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

// Objective-C++ only: the Metal state of the backend

#ifndef METAL_INTERNAL_H
#define METAL_INTERNAL_H

#import <Metal/Metal.h>

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gpu_backend_metal.h"
#include "FDTD/kernels/cell_update.h"

//! The first binding points of the current update of the UPML kernels and of the point kernels of its
//! blocks, after those of the voltage update: a block binds everything once (see metal_kernels.metal)
enum {METAL_CURRENTS_ARGS = 13, METAL_POINT_ARGS = 26};

//! Grid size (number of mesh lines)
struct Metal_GridDim
{
	uint32_t nx, ny, nz;
};

//! Device, work stream and kernels, shared by the backends of all grids of a simulation (see NewSubGridBackend())
struct Metal_Context
{
	id<MTLDevice> device;
	id<MTLCommandQueue> queue;
	id<MTLCommandBuffer> cmd;
	id<MTLCommandBuffer> pending;   //!< last committed command buffer not yet waited on by the engine thread
	id<MTLComputeCommandEncoder> enc;

	std::map<std::string, id<MTLComputePipelineState>> pipelines;
	id<MTLLibrary> library;   //!< all kernels, see Pipeline()
	id<MTLBinaryArchive> binaryArchive;
	std::string archivePath;

	//! the buffers the kernels reach through pointers in their arguments (the cell model, the device extensions):
	//! every encoder declares them resident (useResources), see Encoder()
	std::vector< id<MTLBuffer> > resources;
	//! the gpuAddress of every buffer of DeviceAlloc() and its buffer, for DeviceDownload()
	std::map<uint64_t, id<MTLBuffer>> addresses;

	//! The pipeline of kernel \a function, the kernels compiled at the first call (metal_cm_source.h, see FDTD/CMakeLists.txt)
	id<MTLComputePipelineState> Pipeline(const char* function);

	//! The encoder of the current batch, created on demand
	id<MTLComputeCommandEncoder> Encoder();

	id<MTLCommandBuffer> NewCommandBuffer();

	//! Declare the buffers the kernels reach through pointers resident in \a encoder
	void UseResources(id<MTLComputeCommandEncoder> encoder);

	//! Commit the current batch and wait for it to finish
	void Flush();

	//! Commit the current batch without waiting, returns its command buffer (nil if empty)
	id<MTLCommandBuffer> Commit();
};


//! State of one grid
/*!
  ARC owns the Metal objects below: they are released with the Impl, which the backend deletes.
  */
struct GPU_Backend_Metal::Impl
{
	std::shared_ptr<Metal_Context> ctx;   //!< shared with the sub-grid backends: one queue, so all grids run in order
	id<MTLDevice> device;

	Metal_GridDim dim;
	size_t numCells;    //!< nx*ny*nz, the field buffers hold 3*numCells values

	id<MTLBuffer> volt, curr;
	//! The main updates on the cell model (see Init()): per field the node index (16 or 32 bit) and the kernel arguments
	id<MTLComputePipelineState> update[2];
	id<MTLComputePipelineState> update_fast[2];
	id<MTLComputePipelineState> update_uni[2];
	id<MTLComputePipelineState> update_upml[2];
	bool has_fast_x4 = false;
	bool has_upml_x4[2] = {false, false};
	bool packed_upml[2] = {false, false};  //!< cm_index points to packed uniform coefficients, bit 15 marks UPML flux
	bool packed_graded[2] = {false, false}; //!< cm_index points to packed graded coefficients, bit 15 marks UPML flux
	bool has_line_slot[2] = {false, false};
	uint32_t line_slot_split[2] = {0, 0};
	bool field_stateless[2] = {false, false};
	bool field_has_disp[2] = {false, false};
	bool has_uni_ref[2] = {false, false};
	float uni_m[2][3] = {{0,0,0}, {0,0,0}};
	uint32_t z_pml_lo[2] = {0, 0}, z_pml_hi[2] = {0, 0};
	uint32_t sp_nx = 0, sp_ny = 0, sp_nz = 0;
	bool prefix_built = false;
	std::vector<uint32_t> state_prefix[2];   // 3D prefix sum over 4x4x4 blocks for O(1) box-stateless test
	std::vector<uint32_t> nonuni_prefix[2];  // 3D prefix sum over 4x4x4 blocks for O(1) box-uniform test
	id<MTLBuffer> cm_index[2];
	id<MTLBuffer> cm_fast[2];
	id<MTLBuffer> cm_upml_combos[2];
	id<MTLBuffer> cm_upml_prof[2];
	id<MTLBuffer> cm_slot[2];
	id<MTLBuffer> cm_line_slot[2];
	id<MTLBuffer> cm_gxy[2];
	id<MTLBuffer> cm_gz[2];
	id<MTLBuffer> cm_g_axes;
	id<MTLBuffer> cm_state[2];
	size_t cm_state_bytes[2] = {0, 0};
	unsigned int cm_slot_floats[2] = {0, 0};
	CM_Field cm_field[2];

	id<MTLBuffer> energy;           //!< per-line energy sums, see GPU_Backend_Metal::CalcFastEnergy()

	//! One component of a dump in the snapshot, the offsets in bytes
	struct GatherPart
	{
		bool currents;       //!< of the currents, else of the voltages
		size_t field;        //!< the component in the field
		size_t lines;        //!< its line lists in snap_lines
		size_t values;       //!< its raw values in snap
		uint32_t size[3];    //!< its numbers of lines (CM_Grid)
	};
	std::vector<GatherPart> snap_parts;   //!< see GPU_Backend_Metal::SetSnapshotGather()
	id<MTLBuffer> snap_lines, snap;       //!< the line lists and the raw values of the snapshot; nil: no snapshots
	size_t snap_curr;                     //!< the first raw current in snap
	id<MTLCommandBuffer> snap_cmd;        //!< the command buffer copying it

	//! Frequency domain dump accumulated on the device
	struct FieldDFT
	{
		bool currents;
		size_t total;
		unsigned int count;
		id<MTLBuffer> lines;
		id<MTLBuffer> sums;
		std::vector<GatherPart> parts;
	};
	std::vector<FieldDFT> field_dfts;

	//! Multi-step 2.5D wavefront (stateless) & concurrent anti-diagonal SLC-parallelogram (UPML)
	struct Wavefront
	{
		bool active = false;
		bool slc_upml = false;
		bool index16 = false;
		bool hasState = false;
		unsigned int kmax = 4;
		std::vector<uint32_t> slc_bx, slc_by;
		std::vector<GPU_WavefrontExcite> slc_exc_v, slc_exc_i;
		std::vector<GPU_WavefrontProbe> slc_prb;
		id<MTLBuffer> slc_exc_v_buf, slc_exc_i_buf, slc_prb_buf;
		//! The next batch, encoded while the device runs the current one (see EncodeAhead())
		id<MTLCommandBuffer> ahead;
		unsigned int ahead_ts = 0, ahead_steps = 0;
		unsigned int misses = 0;           //!< wrong guesses in a row
		unsigned int now = 0, batch = 0;   //!< the next timestep, and those encoded since the last Synchronize()
		unsigned int period[2] = {0, 0};   //!< of the stops of the host
		id<MTLBuffer> volt2, curr2;           //!< ping-pong secondary fields (Private storage!)
		id<MTLBuffer> stateV2, stateI2;       //!< ping-pong secondary UPML/dispersive state (Private storage!)
		id<MTLBuffer> g_axes;                 //!< packed 1D gx/gy/gz for V and I
		id<MTLBuffer> g_axes_uniform;         //!< g_axes with 6 outer PEC/PMC face zeroing baked in for wf_uniform
		id<MTLBuffer> combosV, combosI;       //!< WF_BranchlessCombo tables
		id<MTLBuffer> uniform_tiles;
		id<MTLBuffer> branchless_tiles;
		id<MTLBuffer> branchless_exc_tiles;
		id<MTLBuffer> upml_tiles;
		id<MTLBuffer> upml_z16_tiles;
		id<MTLBuffer> disp_tiles;
		uint32_t num_uniform = 0;
		uint32_t num_branchless = 0;
		uint32_t num_branchless_exc = 0;
		uint32_t num_upml = 0;
		uint32_t num_upml_z16 = 0;
		uint32_t num_disp = 0;
		id<MTLBuffer> excites_buf;
		id<MTLBuffer> probes_buf;
		uint32_t num_exc = 0;
		uint32_t num_probes = 0;
	};
	Wavefront wf;
	// Lightweight host copies kept from Init() for PrepareWavefront() classification
	std::vector<float> wf_g_axes;
	std::vector<CM_Combo> wf_combos[2];
	bool wf_index16 = false;
	bool wf_has_state = false;
	void BuildPrefixes();

	//! Encode \a steps timesteps from \a ts of the UPML slabs into \a cmd
	void EncodeSlabs(id<MTLCommandBuffer> cmd, unsigned int ts, unsigned int steps);
	//! Bind the arguments of the UPML kernel of field \a f, except the grid and the box
	void BindUpml(id<MTLComputeCommandEncoder> enc, int f);
	void DispatchUpml(id<MTLComputeCommandEncoder> enc, const CM_Box& b);
	//! Encode the batch that probably follows, to be committed by RunWavefront() if it does
	void EncodeAhead();
	id<MTLCommandBuffer> TakeAhead(unsigned int ts, unsigned int steps);

	id<MTLComputePipelineState> Pipeline(const char* function) {return ctx->Pipeline(function);}
	id<MTLComputeCommandEncoder> Encoder() {return ctx->Encoder();}
	void Flush() {ctx->Flush();}

	//! Buffer of \a bytes in shared storage (host and device see the same memory), initialized with \a data or zero
	id<MTLBuffer> NewBuffer(size_t bytes, const void* data=NULL);
	//! NewBuffer() that the kernels reach through a pointer: resident in every encoder, its gpuAddress returned
	uint64_t NewResource(size_t bytes, const void* data=NULL);

	//! Dispatch \a pso with one thread per (i,j,k), i fastest; the pipeline and its arguments must be set on Encoder()
	/*!
	  Serial dispatches see the results of all previous dispatches.
	  */
	void Dispatch(id<MTLComputePipelineState> pso, size_t ni, size_t nj=1, size_t nk=1);

};

#endif // METAL_INTERNAL_H
