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

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "metal_internal.h"
#include "metal_cm_source.h"
#include "FDTD/operator.h"
#include "FDTD/engine_plan.h"
#include "FDTD/gpu_cell_model.h"
#include "FDTD/kernels/ext_ops.h"
#include "tools/useful.h"

/***************************** Impl *****************************/

// MTLBuffer.contents returns an inner pointer. ARC otherwise autoreleases the
// buffer, keeping it past the run when the caller (e.g. Python) has no pool.
// The backend owns the buffer for as long as the returned pointer is used.
static void* BufferContents(id<MTLBuffer> buffer)
{
	__attribute__((objc_precise_lifetime)) id<MTLBuffer> owner = buffer;
	return owner.contents;
}

static std::string MetalError(NSError* error)
{
	const char* message = [[error localizedDescription] UTF8String];
	return message ? message : "unknown Metal error";
}

id<MTLComputePipelineState> Metal_Context::Pipeline(const char* function)
{
	std::map<std::string, id<MTLComputePipelineState>>::iterator it = pipelines.find(function);
	if (it!=pipelines.end())
		return it->second;

	@autoreleasepool
	{
		MTLCompileOptions* options = [MTLCompileOptions new];
		// keep IEEE float semantics, the engines must agree with the CPU
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
		if (@available(macOS 15.0, *))
			options.mathMode = MTLMathModeSafe;
		else
#endif
		{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
			options.fastMathEnabled = NO;
#pragma clang diagnostic pop
		}

		// all kernels in one library, compiled once
		NSError* error = nil;
		if (!library)
		{
			library = [device newLibraryWithSource:[NSString stringWithUTF8String:METAL_CM_SOURCE] options:options error:&error];
			if (!library)
				throw std::runtime_error(std::string("GPU_Backend_Metal: kernel compilation failed: ") + MetalError(error));
		}
		id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:function]];
		if (!fn)
			throw std::runtime_error(std::string("GPU_Backend_Metal: kernel not found: ") + function);
		id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
		if (!pso)
			throw std::runtime_error(std::string("GPU_Backend_Metal: pipeline creation failed: ") + MetalError(error));
		pipelines[function] = pso;
		return pso;
	}
}

id<MTLComputeCommandEncoder> Metal_Context::Encoder()
{
	if (enc)
		return enc;
	// command buffer and encoder are autoreleased: without a pool they would pile up for a run
	@autoreleasepool
	{
		cmd = [queue commandBuffer];
		if (!cmd)
			throw std::runtime_error("GPU_Backend_Metal: command buffer allocation failed");
		// Each half step reads the previous one's results, in dispatch order.
		enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
		if (!enc)
		{
			cmd = nil;
			throw std::runtime_error("GPU_Backend_Metal: compute encoder allocation failed");
		}
		// the buffers the kernels reach through pointers in their arguments, in one call
		if (!resources.empty())
		{
			std::vector<__unsafe_unretained id<MTLResource>> list(resources.begin(), resources.end());
			[enc useResources:list.data() count:list.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
		}
	}
	return enc;
}

id<MTLCommandBuffer> Metal_Context::Commit()
{
	if (!cmd)
		return nil;
	id<MTLCommandBuffer> committed = cmd;
	@autoreleasepool
	{
		[enc endEncoding];
		[cmd commit];
		enc = nil;
		cmd = nil;
	}
	return committed;
}

static void WaitForCommand(id<MTLCommandBuffer> cmd, const char* what)
{
	if (!cmd)
		return;
	@autoreleasepool
	{
		[cmd waitUntilCompleted];
		if (cmd.status==MTLCommandBufferStatusError)
			throw std::runtime_error(std::string("GPU_Backend_Metal: ") + what + " failed: " + MetalError(cmd.error));
	}
}

void Metal_Context::Flush()
{
	WaitForCommand(Commit(), "command buffer");
}

id<MTLBuffer> GPU_Backend_Metal::Impl::NewBuffer(size_t bytes, const void* data)
{
	// shared storage: the host and the kernels work on the same pages, so the fields never
	// have to be transferred. Metal rejects a zero length buffer, empty arrays get the minimum.
	const size_t allocBytes = std::max(bytes, (size_t)4);
	id<MTLBuffer> buf = [device newBufferWithLength:allocBytes options:MTLResourceStorageModeShared];
	if (!buf)
		throw std::runtime_error("GPU_Backend_Metal: buffer allocation failed");
	if (data && bytes)
	{
		if (bytes >= (size_t)4<<20)
		{
			const unsigned int nt = AvailableThreads();
			char* dst = static_cast<char*>(BufferContents(buf));
			const char* src = static_cast<const char*>(data);
			ParallelFor(bytes, nt, [dst, src](unsigned int, size_t b, size_t e) {
				std::memcpy(dst + b, src + b, e - b);
			});
		}
		else
			std::memcpy(BufferContents(buf), data, bytes);
	}
	else if (allocBytes >= (size_t)4<<20)
	{
		const unsigned int nt = AvailableThreads();
		char* dst = static_cast<char*>(BufferContents(buf));
		const size_t len = [buf length];
		ParallelFor(len, nt, [dst](unsigned int, size_t b, size_t e) {
			std::memset(dst + b, 0, e - b);
		});
	}
	else
		std::memset(BufferContents(buf), 0, [buf length]);
	return buf;
}

uint64_t GPU_Backend_Metal::Impl::NewResource(size_t bytes, const void* data)
{
	id<MTLBuffer> buf = NewBuffer(bytes, data);
	ctx->resources.push_back(buf);
	if (ctx->enc)   // an encoder already open declares it too
		[ctx->enc useResource:buf usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
	uint64_t address = 0;
	if (@available(macOS 13.0, *))
		address = buf.gpuAddress;
	ctx->addresses[address] = buf;
	return address;
}

void GPU_Backend_Metal::Impl::Dispatch(id<MTLComputePipelineState> pso, size_t ni, size_t nj, size_t nk)
{
	if (ni==0 || nj==0 || nk==0)
		return;
	id<MTLComputeCommandEncoder> enc = Encoder();
	// wide in the first dimension: the callers pass z first, which is contiguous in ArrayNIJK
	NSUInteger w = pso.threadExecutionWidth;
	NSUInteger h = std::max<NSUInteger>(1, std::min<NSUInteger>(4, pso.maxTotalThreadsPerThreadgroup / w));
	MTLSize size = (nj>1) ? MTLSizeMake(w, h, 1) : MTLSizeMake(std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, 256), 1, 1);
	[enc dispatchThreads:MTLSizeMake(ni, nj, nk) threadsPerThreadgroup:size];
}

/***************************** GPU_Backend_Metal *****************************/

namespace
{
int MetalDeviceCount()
{
	@autoreleasepool
	{
		return MTLCreateSystemDefaultDevice() ? 1 : 0;
	}
}

bool MetalDeviceInfo(int n, GPU_DeviceInfo* info)
{
	@autoreleasepool
	{
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		if ((n!=0) || !device)
			return false;
		snprintf(info->name, sizeof(info->name), "%s", [[device name] UTF8String]);
		info->memory = [device recommendedMaxWorkingSetSize];
		info->integrated = [device hasUnifiedMemory];
		return true;
	}
}

GPU_Backend* NewMetalBackend(int n)
{
	return n==0 ? GPU_Backend_Metal::New() : NULL;
}
}

const GPU_Plugin* GPU_Backend_Metal::Plugin()
{
	// built into libopenEMS, never loaded as a plugin: no build id to check
	static const GPU_Plugin plugin = {"", "metal", MetalDeviceCount, MetalDeviceInfo, NewMetalBackend};
	return &plugin;
}

GPU_Backend_Metal* GPU_Backend_Metal::New()
{
	@autoreleasepool   // a Python caller has none
	{
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		if (!device)
			return NULL;
		id<MTLCommandQueue> queue = [device newCommandQueue];
		if (!queue)
		{
			std::cerr << "GPU_Backend_Metal: command queue allocation failed" << std::endl;
			return NULL;
		}
		auto impl = std::make_unique<Impl>();
		impl->ctx = std::make_shared<Metal_Context>();
		impl->ctx->device = device;
		impl->ctx->queue = queue;
		impl->device = device;
		impl->numCells = 0;
		return new GPU_Backend_Metal(impl.release());
	}
}

GPU_Backend* GPU_Backend_Metal::NewSubGridBackend()
{
	auto impl = std::make_unique<Impl>();
	impl->ctx = d->ctx;
	impl->device = d->device;
	impl->numCells = 0;
	return new GPU_Backend_Metal(impl.release());
}

GPU_Backend_Metal::GPU_Backend_Metal(Impl* impl)
{
	d = impl;
}

GPU_Backend_Metal::~GPU_Backend_Metal()
{
	// run out the encoded batch: its encoder must be ended, and the device must be done
	// before ARC releases the buffers; a device error was reported already, do not throw here
	try
	{
		d->Flush();
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;
	}
	delete d;
}

std::string GPU_Backend_Metal::GetName() const
{
	@autoreleasepool   // a Python caller has none
	{
		return std::string("Metal (") + [[d->device name] UTF8String] + ")";
	}
}

bool GPU_Backend_Metal::Init(const Operator* op, const GPU_CellModel& m)
{
	// the kernels reach the model through the gpuAddress of its buffers
	if (@available(macOS 13.0, *)) {}
	else
	{
		std::cerr << "GPU_Backend_Metal::Init: Error: the Metal backend needs macOS 13 or newer" << std::endl;
		return false;
	}
	unsigned int numLines[3];
	for (int n=0; n<3; ++n)
		numLines[n] = op->GetNumberOfLines(n, true);
	if ((m.numLines[0]!=numLines[0]) || (m.numLines[1]!=numLines[1]) || (m.numLines[2]!=numLines[2]))
		return false;
	d->dim.nx = numLines[0];
	d->dim.ny = numLines[1];
	d->dim.nz = numLines[2];
	d->numCells = (size_t)numLines[0]*numLines[1]*numLines[2];

	// the fields: bound to the main kernels, reached through pointers by the extensions
	const size_t bytes = 3*d->numCells*sizeof(float);
	d->volt = d->NewBuffer(bytes);
	d->curr = d->NewBuffer(bytes);
	for (id<MTLBuffer> f : {d->volt, d->curr})
	{
		d->ctx->resources.push_back(f);
		if (@available(macOS 13.0, *))
			d->ctx->addresses[f.gpuAddress] = f;
	}

	const bool index16 = m.Index16();
	size_t total = 0;
	for (int f=0; f<2; ++f)
	{
		const GPU_CellModel::Field& src = m.field[f];
		CM_Field& F = d->cm_field[f];
		std::memset(&F, 0, sizeof(F));
		if (index16)
		{
			// converted straight into the shared buffer in parallel, no host copy of the whole index
			const size_t count = src.index.size();
			d->cm_index[f] = [d->device newBufferWithLength:std::max(count*sizeof(uint16_t), (size_t)4) options:MTLResourceStorageModeShared];
			if (!d->cm_index[f])
				throw std::runtime_error("GPU_Backend_Metal: buffer allocation failed");
			uint16_t* dst = static_cast<uint16_t*>(BufferContents(d->cm_index[f]));
			const uint32_t* sptr = src.index.data();
			if (count >= 65536)
				ParallelFor(count, AvailableThreads(), [dst, sptr](unsigned int, size_t b, size_t e) {
					for (size_t i=b; i<e; ++i)
						dst[i] = (uint16_t)sptr[i];
				});
			else
				for (size_t i=0; i<count; ++i)
					dst[i] = (uint16_t)sptr[i];
		}
		else
			d->cm_index[f] = d->NewBuffer(src.index.size()*sizeof(uint32_t), src.index.data());
		auto res = [&](const auto& v) {total += v.size()*sizeof(v[0]); return d->NewResource(v.size()*sizeof(v[0]), v.empty() ? NULL : v.data());};
		F.combos = (const CM_Combo*)res(src.combos);
		F.slot = (const uint32_t*)res(src.slot);
		F.numSlots = src.numSlots;
		F.state = (float*)d->NewResource(src.numSlots*src.slotFloats*sizeof(float));   // zero
		total += src.numSlots*src.slotFloats*sizeof(float);
		F.poles = (const CM_Pole*)res(src.poles);
		for (int q=0; q<5; ++q)
			F.profile[q] = (const float*)res(src.profile[q]);
		for (int n=0; n<3; ++n)
		{
			F.gxy[n] = (const float*)res(src.gxy[n]);
			F.gz[n] = (const float*)res(src.gz[n]);
		}
		if (g_settings.GetVerboseLevel()>0)
			std::cout << "GPU_Backend_Metal: cell model, " << (f ? "currents" : "voltages") << ": " << src.combos.size() << " combinations, "
			          << src.numSlots << " state slots of " << src.slotFloats << " floats, " << src.poles.size() << " poles" << std::endl;
	}
	if (g_settings.GetVerboseLevel()>0)
		std::cout << "GPU_Backend_Metal: cell model on the device, " << (total + 2*d->numCells*(index16 ? 2 : 4))/1048576
		          << " MiB, " << (index16 ? 16 : 32) << " bit node index" << std::endl;

	d->wf_index16 = index16;
	d->wf_has_state = (m.field[0].numSlots > 0) || (m.field[1].numSlots > 0);
	d->wf_combos[0] = m.field[0].combos;
	d->wf_combos[1] = m.field[1].combos;
	d->wf_g_axes.clear();
	for (int f=0; f<2; ++f)
	{
		for (int n=0; n<3; ++n)
			d->wf_g_axes.insert(d->wf_g_axes.end(), m.field[f].gx[n].begin(), m.field[f].gx[n].end());
		for (int n=0; n<3; ++n)
			d->wf_g_axes.insert(d->wf_g_axes.end(), m.field[f].gy[n].begin(), m.field[f].gy[n].end());
		for (int n=0; n<3; ++n)
			d->wf_g_axes.insert(d->wf_g_axes.end(), m.field[f].gz[n].begin(), m.field[f].gz[n].end());
	}

	// Select both kernels once. The material index and the offset in the field are independent.
	const bool small = GPU_FieldIndex32(d->numCells);
	d->update[0] = d->Pipeline(small ? (index16 ? "cm_voltages16" : "cm_voltages32")
	                                 : (index16 ? "cm_voltages16_wide" : "cm_voltages32_wide"));
	d->update[1] = d->Pipeline(small ? (index16 ? "cm_currents16" : "cm_currents32")
	                                 : (index16 ? "cm_currents16_wide" : "cm_currents32_wide"));
	return true;
}

void GPU_Backend_Metal::Update(bool voltages, const Engine_Box& box)
{
	CM_Box b;
	if (!GPU_UpdateBox(box, d->dim.nx, d->dim.ny, d->dim.nz, b))
		return;
	id<MTLComputePipelineState> pso = d->update[voltages ? 0 : 1];
	id<MTLComputeCommandEncoder> enc = d->Encoder();
	[enc setComputePipelineState:pso];
	[enc setBuffer:(voltages ? d->volt : d->curr) offset:0 atIndex:0];
	[enc setBuffer:(voltages ? d->curr : d->volt) offset:0 atIndex:1];
	[enc setBuffer:d->cm_index[voltages ? 0 : 1] offset:0 atIndex:2];
	[enc setBytes:&d->cm_field[voltages ? 0 : 1] length:sizeof(CM_Field) atIndex:3];
	const uint32_t grid[3] = {d->dim.nx, d->dim.ny, d->dim.nz};   // CM_Grid
	[enc setBytes:grid length:sizeof(grid) atIndex:4];
	[enc setBytes:&b length:sizeof(CM_Box) atIndex:5];
	d->Dispatch(pso, b.z1-b.z0, b.y1-b.y0, b.x1-b.x0);
}

void GPU_Backend_Metal::UpdateVoltages(const Engine_Box& box) {Update(true, box);}
void GPU_Backend_Metal::UpdateCurrents(const Engine_Box& box) {Update(false, box);}

void* GPU_Backend_Metal::DeviceAlloc(size_t bytes, const void* host)
{
	return (void*)d->NewResource(bytes, host);
}

//! the buffer of DeviceAlloc() that holds the device address \a dev, and the offset in it
static id<MTLBuffer> BufferOf(const std::map<uint64_t, id<MTLBuffer>>& addresses, const void* dev, size_t& offset)
{
	const uint64_t a = (uint64_t)dev;
	std::map<uint64_t, id<MTLBuffer>>::const_iterator it = addresses.upper_bound(a);
	if (it==addresses.begin())
		throw std::logic_error("GPU_Backend_Metal: not a device address of the backend");
	--it;
	offset = a - it->first;
	if (offset>=[it->second length])
		throw std::logic_error("GPU_Backend_Metal: not a device address of the backend");
	return it->second;
}

void GPU_Backend_Metal::DeviceDownload(void* host, const void* dev, size_t bytes)
{
	size_t offset;
	id<MTLBuffer> buf = BufferOf(d->ctx->addresses, dev, offset);
	d->Flush();
	std::memcpy(host, (const char*)BufferContents(buf) + offset, bytes);
}

float* GPU_Backend_Metal::DeviceField(bool currents)
{
	uint64_t address = 0;
	if (@available(macOS 13.0, *))
		address = (currents ? d->curr : d->volt).gpuAddress;
	return (float*)address;
}

void GPU_Backend_Metal::RunPoints(GPU_PointOp kind, const void* op, uint64_t begin, uint64_t end, const CM_PointFilter& filter)
{
	if (end<=begin)
		return;
	const char* name = NULL;
	size_t size = 0;
	switch (kind)
	{
#define OP(K, T, n) case K: name = #n; size = sizeof(T); break;
	CM_POINT_OPS(OP)
#undef OP
	}
	if (name==NULL)
		throw std::logic_error("GPU_Backend_Metal: unknown point operation");
	id<MTLComputePipelineState> pso = d->Pipeline(name);
	id<MTLComputeCommandEncoder> enc = d->Encoder();
	[enc setComputePipelineState:pso];
	[enc setBytes:op length:size atIndex:0];
	[enc setBytes:&filter length:sizeof(CM_PointFilter) atIndex:2];
	// The shader adds a 32-bit thread_position_in_grid to the 64-bit base.
	while (begin<end)
	{
		const uint64_t count = std::min<uint64_t>(end-begin, UINT32_MAX);
		const uint64_t range[2] = {begin, begin+count};   // ulong2
		[enc setBytes:range length:sizeof(range) atIndex:1];
		d->Dispatch(pso, count);
		begin += count;
	}
}

static void CopyField(const void* src, void* dst, size_t src_bytes, size_t dst_bytes)
{
	if (src_bytes!=dst_bytes)
		throw std::runtime_error("GPU_Backend_Metal: host and device field size mismatch");
	if (src!=dst)   // nothing to do if the host mirror is the shared buffer
		std::memcpy(dst, src, src_bytes);
}

// unified memory: Engine_GPU maps its host mirror onto these buffers, so the fields never
// travel and Download() only has to wait for the device
FDTD_FLOAT* GPU_Backend_Metal::GetShared(bool currents) const
{
	return static_cast<FDTD_FLOAT*>(BufferContents(currents ? d->curr : d->volt));
}

// the host reads the shared buffers directly, so it has to wait for the encoded batch
void GPU_Backend_Metal::Synchronize()
{
	d->Flush();
}

bool GPU_Backend_Metal::SetSnapshotGather(const std::vector<Engine_GatherRegion>& volt_regions, const std::vector<Engine_GatherRegion>& curr_regions)
{
	// Overlapping regions can cost more than copying both fields. If they do,
	// read the shared fields directly. Each gather dispatch has a 32-bit grid.
	const size_t budget = 6*d->numCells;
	std::vector<uint32_t> lines;
	size_t values = 0;
	d->snap_lines = d->snap = nil;
	d->snap_parts.clear();
	for (int f=0; f<2; ++f)
	{
		if (f==1)
			d->snap_curr = values;
		for (const Engine_GatherRegion& region : (f ? curr_regions : volt_regions))
			for (int n=0; n<3; ++n)
			{
				const size_t count = region.Size(n);
				if (!count)
					continue;
				if (count>UINT32_MAX || count>budget-values)
				{
					if (g_settings.GetVerboseLevel()>0)
						std::cout << "GPU_Backend_Metal: snapshot too large, the dumps read the fields" << std::endl;
					return false;
				}
				Impl::GatherPart part = {f==1, n*d->numCells*sizeof(float), lines.size()*sizeof(uint32_t), values*sizeof(float), {}};
				for (int k=0; k<3; ++k)
				{
					part.size[k] = region.lines[n][k].size();
					lines.insert(lines.end(), region.lines[n][k].begin(), region.lines[n][k].end());
				}
				values += count;
				d->snap_parts.push_back(part);
			}
	}
	if (values==0)
		return false;
	// optional: without them the dumps read the shared field buffers
	d->snap_lines = [d->device newBufferWithBytes:lines.data() length:lines.size()*sizeof(uint32_t) options:MTLResourceStorageModeShared];
	if (d->snap_lines)
		d->snap = [d->device newBufferWithLength:values*sizeof(float) options:MTLResourceStorageModeShared];
	if (d->snap)
		return true;
	d->snap_lines = nil;
	std::cout << "GPU_Backend_Metal: not enough memory for field snapshots, the dumps read the fields" << std::endl;
	return false;
}

// The dump thread reads the raw values (and sums the frequency domain dumps) while the engine keeps
// stepping, so the device copies them into a buffer of their own instead of sharing the field buffers.
bool GPU_Backend_Metal::SnapshotFields(const FDTD_FLOAT* &volt, const FDTD_FLOAT* &curr)
{
	if (!d->snap)
		return false;
	id<MTLComputePipelineState> pso = d->Pipeline("gather_region");
	id<MTLComputeCommandEncoder> enc = d->Encoder();
	[enc setComputePipelineState:pso];
	const uint32_t grid[3] = {d->dim.nx, d->dim.ny, d->dim.nz};   // CM_Grid
	[enc setBytes:grid length:sizeof(grid) atIndex:3];
	for (const Impl::GatherPart& part : d->snap_parts)
	{
		[enc setBuffer:(part.currents ? d->curr : d->volt) offset:part.field atIndex:0];
		[enc setBuffer:d->snap_lines offset:part.lines atIndex:1];
		[enc setBuffer:d->snap offset:part.values atIndex:2];
		[enc setBytes:part.size length:sizeof(part.size) atIndex:4];
		d->Dispatch(pso, (size_t)part.size[0]*part.size[1]*part.size[2]);
	}
	// commit without waiting: the next timesteps are encoded into a new command buffer,
	// which the device executes after this one
	d->snap_cmd = d->ctx->Commit();
	volt = static_cast<const FDTD_FLOAT*>(BufferContents(d->snap));
	curr = volt + d->snap_curr;
	return true;
}

// called from the dump thread, while the main thread encodes the next timesteps
void GPU_Backend_Metal::WaitSnapshot()
{
	WaitForCommand(d->snap_cmd, "field snapshot");
}

int GPU_Backend_Metal::AddFieldDFT(bool h_field, const Engine_GatherRegion& region, unsigned int count)
{
	const size_t total = region.Size();
	if ((total==0) || (count==0) || (total>UINT32_MAX))
		return -1;
	Impl::FieldDFT dft;
	dft.currents = h_field;
	dft.total = total;
	dft.count = count;
	std::vector<uint32_t> lines;
	size_t values = 0;
	for (int n=0; n<3; ++n)
	{
		const size_t c = region.Size(n);
		if (!c)
			continue;
		if (c > UINT32_MAX)
			return -1;
		Impl::GatherPart part = {h_field, n*d->numCells*sizeof(float), lines.size()*sizeof(uint32_t), values, {}};
		for (int k=0; k<3; ++k)
		{
			part.size[k] = (uint32_t)region.lines[n][k].size();
			lines.insert(lines.end(), region.lines[n][k].begin(), region.lines[n][k].end());
		}
		values += c;
		dft.parts.push_back(part);
	}
	dft.lines = [d->device newBufferWithBytes:lines.data() length:lines.size()*sizeof(uint32_t) options:MTLResourceStorageModeShared];
	if (!dft.lines)
		return -1;
	dft.sums = [d->device newBufferWithLength:total*count*2*sizeof(float) options:MTLResourceStorageModeShared];
	if (!dft.sums)
		return -1;
	std::memset(BufferContents(dft.sums), 0, total*count*2*sizeof(float));
	d->field_dfts.push_back(dft);
	return (int)d->field_dfts.size()-1;
}

void GPU_Backend_Metal::AccumulateFieldDFT(int dftId, const std::vector<std::complex<float>>& weights)
{
	if ((dftId<0) || ((size_t)dftId>=d->field_dfts.size()))
		return;
	const Impl::FieldDFT& dft = d->field_dfts[dftId];
	const unsigned int count = (unsigned int)std::min<size_t>(dft.count, weights.size());
	id<MTLComputePipelineState> pso = d->Pipeline("field_dft_part");
	id<MTLComputeCommandEncoder> enc = d->Encoder();
	[enc setComputePipelineState:pso];
	const uint32_t grid[3] = {d->dim.nx, d->dim.ny, d->dim.nz};
	[enc setBytes:grid length:sizeof(grid) atIndex:3];
	struct Metal_DFTWeights { uint32_t nw, total, offset, pad; float w[32][2]; };
	for (unsigned int k0=0; k0<count; k0+=32)
	{
		Metal_DFTWeights W;
		W.nw = std::min(count-k0, 32u);
		W.total = (uint32_t)dft.total;
		W.pad = 0;
		for (unsigned int k=0; k<W.nw; ++k)
		{
			W.w[k][0] = weights[k0+k].real();
			W.w[k][1] = weights[k0+k].imag();
		}
		const size_t sumOff = (size_t)k0 * dft.total * 2 * sizeof(float);
		[enc setBuffer:dft.sums offset:sumOff atIndex:2];
		for (const Impl::GatherPart& part : dft.parts)
		{
			W.offset = (uint32_t)part.values;
			[enc setBuffer:(part.currents ? d->curr : d->volt) offset:part.field atIndex:0];
			[enc setBuffer:dft.lines offset:part.lines atIndex:1];
			[enc setBytes:part.size length:sizeof(part.size) atIndex:4];
			[enc setBytes:&W length:sizeof(W) atIndex:5];
			d->Dispatch(pso, (size_t)part.size[0]*part.size[1]*part.size[2]);
		}
	}
}

bool GPU_Backend_Metal::ReadFieldDFT(int dftId, unsigned int k, std::vector<std::complex<float>>& sums)
{
	if ((dftId<0) || ((size_t)dftId>=d->field_dfts.size()) || (k>=d->field_dfts[dftId].count))
		return false;
	const Impl::FieldDFT& dft = d->field_dfts[dftId];
	d->Flush();
	sums.resize(dft.total);
	const float* src = static_cast<const float*>(BufferContents(dft.sums)) + (size_t)k*dft.total*2;
	std::memcpy(sums.data(), src, dft.total*2*sizeof(float));
	return true;
}

bool GPU_Backend_Metal::CalcFastEnergy(const unsigned int numNodes[3], double& E_energy, double& H_energy)
{
	E_energy = H_energy = 0;
	Metal_GridDim L = {numNodes[0], numNodes[1], numNodes[2]};
	if ((L.nx>d->dim.nx) || (L.ny>d->dim.ny) || (L.nz>d->dim.nz))
		return false;
	const size_t count = (size_t)L.ny*L.nz;
	if (L.nx==0 || count==0)
		return true;
	if (!d->energy || ([d->energy length] < count*2*sizeof(float)))
		d->energy = d->NewBuffer(count*2*sizeof(float));

	id<MTLComputePipelineState> pso = d->Pipeline("energy_lines");
	id<MTLComputeCommandEncoder> enc = d->Encoder();
	[enc setComputePipelineState:pso];
	[enc setBuffer:d->volt offset:0 atIndex:0];
	[enc setBuffer:d->curr offset:0 atIndex:1];
	[enc setBuffer:d->energy offset:0 atIndex:2];
	const uint32_t grid[3] = {d->dim.nx, d->dim.ny, d->dim.nz}, lines[3] = {L.nx, L.ny, L.nz};   // CM_Grid
	[enc setBytes:grid length:sizeof(grid) atIndex:3];
	[enc setBytes:lines length:sizeof(lines) atIndex:4];
	d->Dispatch(pso, L.nz, L.ny);
	d->Flush();

	const float* partial = static_cast<const float*>(BufferContents(d->energy));
	for (size_t k=0; k<count; ++k)
	{
		E_energy += partial[2*k];
		H_energy += partial[2*k+1];
	}
	return true;
}

void GPU_Backend_Metal::Download(bool currents, ArrayLib::ArrayNIJK<FDTD_FLOAT>& field)
{
	d->Flush();
	CopyField(BufferContents(currents ? d->curr : d->volt), field.data(), 3*d->numCells*sizeof(float), field.size()*sizeof(FDTD_FLOAT));
}

namespace
{
struct WF_BranchlessCombo { float vv0, vv1, vv2, m0, m1, m2; };
struct WF_Tile
{
	uint32_t x0, x1, y0, y1, z0, z1;
	float mv0, mv1, mv2, mi0, mi1, mi2;
	uint32_t has_exc, pad;
};
struct WF_Excite
{
	uint32_t x, y, z, comp;
	float amp;
	uint32_t delay, length, period;
	uint64_t signal_addr;
};
struct WF_Probe
{
	uint32_t x, y, z, comp;
	uint32_t length, pad;
	uint64_t records_addr;
};
struct WF_Params
{
	uint32_t nx, ny, nz, ts, num_exc, num_probes;
};
struct WF_MicroBrick
{
	uint32_t x0, x1, y0, y1, z0, z1;
};

static WF_BranchlessCombo MakeBranchlessCombo(const CM_Combo& cb)
{
	WF_BranchlessCombo out = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
	float* vv[3] = {&out.vv0, &out.vv1, &out.vv2};
	float* mm[3] = {&out.m0, &out.m1, &out.m2};
	for (int n=0; n<3; ++n)
	{
		switch (cb.cls[n])
		{
		case CM_LOSSLESS: *vv[n] = 1.0f; *mm[n] = cb.m[n]; break;
		case CM_LOSSY:    *vv[n] = cb.vv[n]; *mm[n] = cb.m[n]; break;
		case CM_ZERO:     *vv[n] = 0.0f; *mm[n] = 0.0f; break;
		default:          *vv[n] = 1.0f; *mm[n] = 0.0f; break; // CM_SKIP or stateful (never reached in stateless tiles)
		}
	}
	return out;
}
}

void GPU_Backend_Metal::ReleaseWavefront()
{
	d->wf = Impl::Wavefront();
}

unsigned int GPU_Backend_Metal::PrepareWavefront(const std::vector<GPU_WavefrontExcite>& excites, const std::vector<GPU_WavefrontProbe>& probes)
{
	ReleaseWavefront();
	if (!d->wf_index16 || !GPU_FieldIndex32(d->numCells))
		return 0;
	const uint32_t nx = d->dim.nx, ny = d->dim.ny, nz = d->dim.nz;
	if (nx < 24 || ny < 24 || nz < 24)
		return 0;
	// Check memory budget for secondary ping-pong field buffers
	const size_t fbytes = 3 * d->numCells * sizeof(float);
	const uint64_t maxWS = [d->device recommendedMaxWorkingSetSize];
	if (maxWS > 0 && 2 * fbytes > maxWS / 2)
		return 0;

	const uint16_t* idxV = static_cast<const uint16_t*>(BufferContents(d->cm_index[0]));
	const uint16_t* idxI = static_cast<const uint16_t*>(BufferContents(d->cm_index[1]));
	const std::vector<CM_Combo>& cV = d->wf_combos[0];
	const std::vector<CM_Combo>& cI = d->wf_combos[1];

	// Build 4x4x4 micro-grid marking cells with state (UPML / DISP)
	const uint32_t Mx = (nx + 3) / 4, My = (ny + 3) / 4, Mz = (nz + 3) / 4;
	std::vector<uint8_t> mState((size_t)Mx * My * Mz, 0);
	if (d->wf_has_state)
	{
		std::vector<uint8_t> comboStateV(cV.size(), 0), comboStateI(cI.size(), 0);
		for (size_t i=0; i<cV.size(); ++i) comboStateV[i] = (cV[i].state & CM_STATE) ? 1 : 0;
		for (size_t i=0; i<cI.size(); ++i) comboStateI[i] = (cI[i].state & CM_STATE) ? 1 : 0;
		ParallelFor(Mx, AvailableThreads(), [&](unsigned int, size_t mx0, size_t mx1) {
			for (size_t mx=mx0; mx<mx1; ++mx)
			{
				const uint32_t x0 = (uint32_t)(mx * 4), x1 = std::min(nx, x0 + 4);
				for (uint32_t my=0; my<My; ++my)
				{
					const uint32_t y0 = my * 4, y1 = std::min(ny, y0 + 4);
					for (uint32_t mz=0; mz<Mz; ++mz)
					{
						const uint32_t z0 = mz * 4, z1 = std::min(nz, z0 + 4);
						uint8_t st = 0;
						for (uint32_t x=x0; x<x1 && !st; ++x)
							for (uint32_t y=y0; y<y1 && !st; ++y)
							{
								const size_t base = ((size_t)x * ny + y) * nz;
								for (uint32_t z=z0; z<z1; ++z)
									if (comboStateV[idxV[base + z]] || comboStateI[idxI[base + z]])
									{
										st = 1;
										break;
									}
							}
						mState[(mx * My + my) * Mz + mz] = st;
					}
				}
			}
		});
	}

	// Build 4-aligned tile borders along each axis:
	// - When stateless (no UPML/DISP): split 4-cell boundary crust [0,4) and [N-4,N) so interior tiles
	//   avoid outer PEC/PMC planes and qualify for the zero-index wf_uniform_k4 fast-path!
	// - When stateful (e.g. PML_8 covering lines 0..8): detect exact outer stateful shell thickness
	//   so the safe stateless interior starts right after (state_depth + 4) rounded to 4!
	auto buildBorders = [&](uint32_t N, int axis, uint32_t tileW) {
		std::vector<uint32_t> b;
		b.push_back(0);
		uint32_t lo = 0, hi = N;
		if (!d->wf_has_state && N >= 32)
		{
			lo = 4;
			hi = ((N - 4) / 4) * 4;
		}
		else if (d->wf_has_state && N >= 40)
		{
			auto sliceHasState = [&](uint32_t m_idx) {
				if (axis==0) {
					for (uint32_t my=3; my+3<My; ++my)
						for (uint32_t mz=3; mz+3<Mz; ++mz)
							if (mState[((size_t)m_idx * My + my) * Mz + mz]) return true;
				} else if (axis==1) {
					for (uint32_t mx=3; mx+3<Mx; ++mx)
						for (uint32_t mz=3; mz+3<Mz; ++mz)
							if (mState[((size_t)mx * My + m_idx) * Mz + mz]) return true;
				} else {
					for (uint32_t mx=3; mx+3<Mx; ++mx)
						for (uint32_t my=3; my+3<My; ++my)
							if (mState[((size_t)mx * My + my) * Mz + m_idx]) return true;
				}
				return false;
			};
			// Scan outer low blocks (up to 4 blocks = 16 cells) for PML shell
			uint32_t mLo = 0;
			while (mLo < 5 && mLo < (N/8) && sliceHasState(mLo))
				++mLo;
			if (mLo > 0 && mLo < 5)
				lo = (mLo + 1) * 4; // +4 halo margin!
			const uint32_t M_end = (N + 3) / 4;
			uint32_t mHi = 0;
			while (mHi < 5 && mHi < (N/8) && sliceHasState(M_end - 1 - mHi))
				++mHi;
			if (mHi > 0 && mHi < 5)
			{
				uint32_t cand = (M_end - 1 - mHi) * 4;
				if (cand > lo) hi = cand;
			}
		}
		if (lo > 0) b.push_back(lo);
		for (uint32_t p = lo + tileW; p < hi; p += tileW)
			b.push_back(p);
		if (hi < N) b.push_back(hi);
		if (b.back() != N) b.push_back(N);
		return b;
	};

	const uint32_t xChunk = (!d->wf_has_state && nx <= 128) ? 32u : (d->wf_has_state ? 24u : (nx - 8));
	const std::vector<uint32_t> bx = buildBorders(nx, 0, xChunk);
	const std::vector<uint32_t> by = buildBorders(ny, 1, 24u);
	const std::vector<uint32_t> bz = buildBorders(nz, 2, 24u);
	const uint32_t nbx = (uint32_t)bx.size() - 1;
	const uint32_t nby = (uint32_t)by.size() - 1;
	const uint32_t nbz = (uint32_t)bz.size() - 1;

	// Check if a box [x0,x1)x[y0,y1)x[z0,z1) expanded by +-4 has any stateful 4x4x4 micro-brick
	auto hasStateInHalo = [&](uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1, uint32_t z0, uint32_t z1) {
		if (!d->wf_has_state) return false;
		const uint32_t mx0 = (x0 >= 4) ? (x0 - 4) / 4 : 0;
		const uint32_t mx1 = std::min(Mx, (x1 + 4 + 3) / 4);
		const uint32_t my0 = (y0 >= 4) ? (y0 - 4) / 4 : 0;
		const uint32_t my1 = std::min(My, (y1 + 4 + 3) / 4);
		const uint32_t mz0 = (z0 >= 4) ? (z0 - 4) / 4 : 0;
		const uint32_t mz1 = std::min(Mz, (z1 + 4 + 3) / 4);
		for (uint32_t mx=mx0; mx<mx1; ++mx)
			for (uint32_t my=my0; my<my1; ++my)
				for (uint32_t mz=mz0; mz<mz1; ++mz)
					if (mState[((size_t)mx * My + my) * Mz + mz])
						return true;
		return false;
	};

	// Classify tiles: merge consecutive stateless X-intervals per (by, bz) to eliminate X-halo waste!
	std::vector<WF_Tile> uniformTiles, branchlessTiles, branchlessExcTiles;
	std::vector<uint8_t> inS((size_t)Mx * My * Mz, 0);
	uint64_t statelessCells = 0;

	for (uint32_t iy=0; iy<nby; ++iy)
	{
		const uint32_t y0 = by[iy], y1 = by[iy+1];
		for (uint32_t iz=0; iz<nbz; ++iz)
		{
			const uint32_t z0 = bz[iz], z1 = bz[iz+1];
			uint32_t ix = 0;
			while (ix < nbx)
			{
				const uint32_t x0 = bx[ix], x1 = bx[ix+1];
				if (hasStateInHalo(x0, x1, y0, y1, z0, z1))
				{
					// Mark all 4x4x4 blocks covered by this stateful tile in inS
					for (uint32_t mx=x0/4; mx<(x1+3)/4; ++mx)
						for (uint32_t my=y0/4; my<(y1+3)/4; ++my)
							for (uint32_t mz=z0/4; mz<(z1+3)/4; ++mz)
								inS[((size_t)mx * My + my) * Mz + mz] = 1;
					++ix;
					continue;
				}
				// Merge consecutive stateless X-segments when hasState is true (keeps zero X-halo!)
				uint32_t mx_end = x1;
				++ix;
				if (d->wf_has_state)
				{
					while (ix < nbx && !hasStateInHalo(bx[ix], bx[ix+1], y0, y1, z0, z1))
					{
						mx_end = bx[ix+1];
						++ix;
					}
				}
				statelessCells += (uint64_t)(mx_end - x0) * (y1 - y0) * (z1 - z0);

				WF_Tile tile = {x0, mx_end, y0, y1, z0, z1, 0, 0, 0, 0, 0, 0, 0, 0};
				const uint32_t lx0 = (x0 >= 4) ? x0 - 4 : 0, lx1 = std::min(nx, mx_end + 4);
				const uint32_t ly0 = (y0 >= 4) ? y0 - 4 : 0, ly1 = std::min(ny, y1 + 4);
				const uint32_t lz0 = (z0 >= 4) ? z0 - 4 : 0, lz1 = std::min(nz, z1 + 4);
				// Check excitations in load box and probes in core box
				for (const GPU_WavefrontExcite& e : excites)
					if (e.x >= lx0 && e.x < lx1 && e.y >= ly0 && e.y < ly1 && e.z >= lz0 && e.z < lz1)
					{ tile.has_exc |= 1u; break; }
				for (const GPU_WavefrontProbe& p : probes)
					if (p.x >= x0 && p.x < mx_end && p.y >= y0 && p.y < y1 && p.z >= z0 && p.z < z1)
					{ tile.has_exc |= 2u; break; }

				// Check if load box is 100% uniform lossless (and has no excites/probes and avoids outer boundary)
				bool isUniform = (tile.has_exc == 0) && (lx0 > 0) && (ly0 > 0) && (lz0 > 0)
				                 && (lx1 < nx) && (ly1 < ny) && (lz1 < nz);
				if (isUniform)
				{
					const size_t firstIdx = ((size_t)lx0 * ny + ly0) * nz + lz0;
					const uint16_t idV0 = idxV[firstIdx], idI0 = idxI[firstIdx];
					if ((cV[idV0].state & CM_LOSSLESS3) && (cI[idI0].state & CM_LOSSLESS3))
					{
						for (uint32_t x=lx0; x<lx1 && isUniform; ++x)
							for (uint32_t y=ly0; y<ly1 && isUniform; ++y)
							{
								const size_t base = ((size_t)x * ny + y) * nz;
								for (uint32_t z=lz0; z<lz1; ++z)
									if (idxV[base + z] != idV0 || idxI[base + z] != idI0)
									{ isUniform = false; break; }
							}
						if (isUniform)
						{
							tile.mv0 = cV[idV0].m[0]; tile.mv1 = cV[idV0].m[1]; tile.mv2 = cV[idV0].m[2];
							tile.mi0 = cI[idI0].m[0]; tile.mi1 = cI[idI0].m[1]; tile.mi2 = cI[idI0].m[2];
						}
					}
					else
						isUniform = false;
				}
				if (isUniform)
					uniformTiles.push_back(tile);
				else if (tile.has_exc)
					branchlessExcTiles.push_back(tile);
				else
					branchlessTiles.push_back(tile);
			}
		}
	}

	// Only activate wavefront if at least 40% of the domain runs in the K=4 wavefront path
	if (statelessCells * 10 < (uint64_t)d->numCells * 4)
		return 0;

	// Allocate secondary ping-pong fields (Private storage: fastest GPU memory on Apple Silicon!)
	Impl::Wavefront& wf = d->wf;
	wf.volt2 = [d->device newBufferWithLength:fbytes options:MTLResourceStorageModePrivate];
	wf.curr2 = wf.volt2 ? [d->device newBufferWithLength:fbytes options:MTLResourceStorageModePrivate] : nil;
	if (!wf.curr2)
	{
		ReleaseWavefront();
		return 0;
	}
	wf.g_axes = d->NewBuffer(d->wf_g_axes.size() * sizeof(float), d->wf_g_axes.data());
	std::vector<WF_BranchlessCombo> bV(cV.size()), bI(cI.size());
	for (size_t i=0; i<cV.size(); ++i) bV[i] = MakeBranchlessCombo(cV[i]);
	for (size_t i=0; i<cI.size(); ++i) bI[i] = MakeBranchlessCombo(cI[i]);
	wf.combosV = d->NewBuffer(bV.size() * sizeof(WF_BranchlessCombo), bV.data());
	wf.combosI = d->NewBuffer(bI.size() * sizeof(WF_BranchlessCombo), bI.data());
	wf.num_uniform = (uint32_t)uniformTiles.size();
	wf.num_branchless = (uint32_t)branchlessTiles.size();
	wf.num_branchless_exc = (uint32_t)branchlessExcTiles.size();
	if (wf.num_uniform)
		wf.uniform_tiles = d->NewBuffer(uniformTiles.size() * sizeof(WF_Tile), uniformTiles.data());
	if (wf.num_branchless)
		wf.branchless_tiles = d->NewBuffer(branchlessTiles.size() * sizeof(WF_Tile), branchlessTiles.data());
	if (wf.num_branchless_exc)
		wf.branchless_exc_tiles = d->NewBuffer(branchlessExcTiles.size() * sizeof(WF_Tile), branchlessExcTiles.data());

	std::vector<WF_Excite> wExc;
	wExc.reserve(excites.size());
	for (const GPU_WavefrontExcite& e : excites)
		wExc.push_back(WF_Excite{e.x, e.y, e.z, e.comp, e.amp, e.delay, e.length, e.period, (uint64_t)e.signal});
	wf.num_exc = (uint32_t)wExc.size();
	wf.excites_buf = d->NewBuffer(std::max<size_t>(wExc.size(), 1) * sizeof(WF_Excite), wExc.empty() ? NULL : wExc.data());

	std::vector<WF_Probe> wPr;
	wPr.reserve(probes.size());
	for (const GPU_WavefrontProbe& p : probes)
		wPr.push_back(WF_Probe{p.x, p.y, p.z, p.comp, p.length, 0, (uint64_t)p.records});
	wf.num_probes = (uint32_t)wPr.size();
	wf.probes_buf = d->NewBuffer(std::max<size_t>(wPr.size(), 1) * sizeof(WF_Probe), wPr.empty() ? NULL : wPr.data());

	// Build Step B micro-bricks if any stateful cells exist
	bool anyS = false;
	for (uint8_t v : inS) if (v) { anyS = true; break; }
	wf.hasState = anyS;
	if (anyS)
	{
		// Emit coalesced (<=4 along x, <=4 along y, <=32 along z) micro-bricks from a 4x4x4 mask
		auto emitBricks = [&](const std::vector<uint8_t>& mask) {
			std::vector<WF_MicroBrick> out;
			for (uint32_t mx=0; mx<Mx; ++mx)
			{
				const uint32_t x0 = mx * 4, x1 = std::min(nx, x0 + 4);
				for (uint32_t my=0; my<My; ++my)
				{
					const uint32_t y0 = my * 4, y1 = std::min(ny, y0 + 4);
					uint32_t mz = 0;
					while (mz < Mz)
					{
						if (!mask[((size_t)mx * My + my) * Mz + mz]) { ++mz; continue; }
						const uint32_t mz_start = mz;
						while (mz < Mz && (mz - mz_start) < 8 && mask[((size_t)mx * My + my) * Mz + mz])
							++mz;
						out.push_back(WF_MicroBrick{x0, x1, y0, y1, mz_start * 4, std::min(nz, mz * 4)});
					}
				}
			}
			return out;
		};

		// Dilate inS by [neg, pos] in 4x4x4 blocks (each step covers exact [-r, +(r+1)] / [-r, +r]!)
		auto dilate = [&](int negBlocks, int posBlocks) {
			std::vector<uint8_t> out((size_t)Mx * My * Mz, 0);
			for (uint32_t mx=0; mx<Mx; ++mx)
				for (uint32_t my=0; my<My; ++my)
					for (uint32_t mz=0; mz<Mz; ++mz)
					{
						if (!inS[((size_t)mx * My + my) * Mz + mz]) continue;
						const uint32_t ax0 = (uint32_t)std::max(0, (int)mx - negBlocks);
						const uint32_t ax1 = std::min(Mx, (uint32_t)((int)mx + posBlocks + 1));
						const uint32_t ay0 = (uint32_t)std::max(0, (int)my - negBlocks);
						const uint32_t ay1 = std::min(My, (uint32_t)((int)my + posBlocks + 1));
						const uint32_t az0 = (uint32_t)std::max(0, (int)mz - negBlocks);
						const uint32_t az1 = std::min(Mz, (uint32_t)((int)mz + posBlocks + 1));
						for (uint32_t a=ax0; a<ax1; ++a)
							for (uint32_t b=ay0; b<ay1; ++b)
								for (uint32_t c=az0; c<az1; ++c)
									out[((size_t)a * My + b) * Mz + c] = 1;
					}
			return out;
		};

		// Backward causality radii for s=0,1,2,3:
		// s=0: V [-3,+4] -> dilate(1,1), I [-3,+3] -> dilate(1,1)
		// s=1: V [-2,+3] -> dilate(1,1), I [-2,+2] -> dilate(1,1)
		// s=2: V [-1,+2] -> dilate(1,1), I [-1,+1] -> dilate(1,1)
		// s=3: V [ 0,+1] -> dilate(0,1), I [ 0, 0] -> inS
		const std::vector<uint8_t> maskBoth = dilate(1, 1);
		const std::vector<uint8_t> maskPos1 = dilate(0, 1);
		const std::vector<WF_MicroBrick> bBoth = emitBricks(maskBoth);
		const std::vector<WF_MicroBrick> bPos1 = emitBricks(maskPos1);
		const std::vector<WF_MicroBrick> bS    = emitBricks(inS);

		id<MTLBuffer> bufBoth = d->NewBuffer(bBoth.size() * sizeof(WF_MicroBrick), bBoth.data());
		id<MTLBuffer> bufPos1 = d->NewBuffer(bPos1.size() * sizeof(WF_MicroBrick), bPos1.data());
		id<MTLBuffer> bufS    = d->NewBuffer(bS.size()    * sizeof(WF_MicroBrick), bS.data());
		for (int s=0; s<3; ++s)
		{
			wf.v_bricks[s] = bufBoth; wf.num_v_bricks[s] = (uint32_t)bBoth.size();
			wf.i_bricks[s] = bufBoth; wf.num_i_bricks[s] = (uint32_t)bBoth.size();
		}
		wf.v_bricks[3] = bufPos1; wf.num_v_bricks[3] = (uint32_t)bPos1.size();
		wf.i_bricks[3] = bufS;    wf.num_i_bricks[3] = (uint32_t)bS.size();
		wf.copy_bricks = bufS;    wf.num_copy_bricks = (uint32_t)bS.size();

		// Pre-filter excites for each Step B half-step mask, and probes owned by S
		for (int s=0; s<4; ++s)
		{
			const std::vector<uint8_t>& mv = (s < 3) ? maskBoth : maskPos1;
			const std::vector<uint8_t>& mi = (s < 3) ? maskBoth : inS;
			std::vector<WF_Excite> ev, ei;
			for (const WF_Excite& e : wExc)
			{
				const size_t midx = ((size_t)(e.x/4) * My + (e.y/4)) * Mz + (e.z/4);
				if (e.comp < 3u && mv[midx]) ev.push_back(e);
				if (e.comp >= 3u && mi[midx]) ei.push_back(e);
			}
			wf.num_b_v_exc[s] = (uint32_t)ev.size();
			if (!ev.empty()) wf.b_v_excites[s] = d->NewBuffer(ev.size() * sizeof(WF_Excite), ev.data());
			wf.num_b_i_exc[s] = (uint32_t)ei.size();
			if (!ei.empty()) wf.b_i_excites[s] = d->NewBuffer(ei.size() * sizeof(WF_Excite), ei.data());
		}
		std::vector<WF_Probe> bp;
		for (const WF_Probe& p : wPr)
		{
			const size_t midx = ((size_t)(p.x/4) * My + (p.y/4)) * Mz + (p.z/4);
			if (inS[midx]) bp.push_back(p);
		}
		wf.num_b_probes = (uint32_t)bp.size();
		if (!bp.empty()) wf.b_probes = d->NewBuffer(bp.size() * sizeof(WF_Probe), bp.data());
	}

	wf.active = true;
	wf.index16 = true;
	if (g_settings.GetVerboseLevel()>0)
		std::cout << "GPU_Backend_Metal: wavefront K=4 (" << wf.num_uniform << " uniform, " << wf.num_branchless
		          << " branchless, " << wf.num_branchless_exc << " exc tiles, " << (100.0 * statelessCells / d->numCells) << "% K=4 stateless"
		          << (wf.hasState ? ", " + std::to_string(wf.num_copy_bricks) + " stateful micro-bricks" : "") << ")" << std::endl;
	return 4;
}

void GPU_Backend_Metal::RunWavefront(unsigned int ts, unsigned int steps)
{
	const Impl::Wavefront& wf = d->wf;
	if (!wf.active || (steps % 8 != 0))
		throw std::logic_error("GPU_Backend_Metal::RunWavefront: invalid wavefront call");

	id<MTLComputePipelineState> psoUni   = wf.num_uniform ? d->Pipeline("wf_uniform_k4") : nil;
	id<MTLComputePipelineState> psoBr    = wf.num_branchless ? d->Pipeline("wf_branchless_k4") : nil;
	id<MTLComputePipelineState> psoBrExc = wf.num_branchless_exc ? d->Pipeline("wf_branchless_exc_k4") : nil;
	id<MTLComputePipelineState> psoBV    = wf.hasState ? d->Pipeline("wf_bricks_volt16") : nil;
	id<MTLComputePipelineState> psoBI    = wf.hasState ? d->Pipeline("wf_bricks_curr16") : nil;
	id<MTLComputePipelineState> psoCopy  = wf.hasState ? d->Pipeline("wf_copy_bricks") : nil;
	id<MTLComputePipelineState> psoExc   = wf.hasState ? d->Pipeline("wf_apply_excites_step") : nil;
	id<MTLComputePipelineState> psoPrb   = wf.hasState ? d->Pipeline("wf_record_probes_step") : nil;

	id<MTLComputeCommandEncoder> enc = d->Encoder();
	const uint32_t grid[3] = {d->dim.nx, d->dim.ny, d->dim.nz};
	id<MTLBuffer> va = d->volt, ia = d->curr, vb = wf.volt2, ib = wf.curr2;

	for (unsigned int off=0; off<steps; off+=4)
	{
		const WF_Params P = {d->dim.nx, d->dim.ny, d->dim.nz, ts + off, wf.num_exc, wf.num_probes};
		// Step A: advance all stateless K=4 tiles from (va, ia) -> (vb, ib)
		if (wf.num_uniform)
		{
			[enc setComputePipelineState:psoUni];
			[enc setBuffer:va offset:0 atIndex:0];
			[enc setBuffer:ia offset:0 atIndex:1];
			[enc setBuffer:vb offset:0 atIndex:2];
			[enc setBuffer:ib offset:0 atIndex:3];
			[enc setBytes:&P length:sizeof(P) atIndex:4];
			[enc setBuffer:wf.uniform_tiles offset:0 atIndex:5];
			[enc setBuffer:wf.g_axes offset:0 atIndex:6];
			[enc dispatchThreadgroups:MTLSizeMake(wf.num_uniform, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
		}
		if (wf.num_branchless)
		{
			[enc setComputePipelineState:psoBr];
			[enc setBuffer:va offset:0 atIndex:0];
			[enc setBuffer:ia offset:0 atIndex:1];
			[enc setBuffer:vb offset:0 atIndex:2];
			[enc setBuffer:ib offset:0 atIndex:3];
			[enc setBytes:&P length:sizeof(P) atIndex:4];
			[enc setBuffer:wf.branchless_tiles offset:0 atIndex:5];
			[enc setBuffer:wf.g_axes offset:0 atIndex:6];
			[enc setBuffer:d->cm_index[0] offset:0 atIndex:7];
			[enc setBuffer:d->cm_index[1] offset:0 atIndex:8];
			[enc setBuffer:wf.combosV offset:0 atIndex:9];
			[enc setBuffer:wf.combosI offset:0 atIndex:10];
			[enc dispatchThreadgroups:MTLSizeMake(wf.num_branchless, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
		}
		if (wf.num_branchless_exc)
		{
			[enc setComputePipelineState:psoBrExc];
			[enc setBuffer:va offset:0 atIndex:0];
			[enc setBuffer:ia offset:0 atIndex:1];
			[enc setBuffer:vb offset:0 atIndex:2];
			[enc setBuffer:ib offset:0 atIndex:3];
			[enc setBytes:&P length:sizeof(P) atIndex:4];
			[enc setBuffer:wf.branchless_exc_tiles offset:0 atIndex:5];
			[enc setBuffer:wf.g_axes offset:0 atIndex:6];
			[enc setBuffer:d->cm_index[0] offset:0 atIndex:7];
			[enc setBuffer:d->cm_index[1] offset:0 atIndex:8];
			[enc setBuffer:wf.combosV offset:0 atIndex:9];
			[enc setBuffer:wf.combosI offset:0 atIndex:10];
			[enc setBuffer:wf.excites_buf offset:0 atIndex:11];
			[enc setBuffer:wf.probes_buf offset:0 atIndex:12];
			[enc dispatchThreadgroups:MTLSizeMake(wf.num_branchless_exc, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
		}
		// Step B: advance stateful micro-bricks IN-PLACE on (va, ia) for s=0..3, then copy S -> (vb, ib)
		if (wf.hasState)
		{
			for (int s=0; s<4; ++s)
			{
				// Voltage half-step s
				[enc setComputePipelineState:psoBV];
				[enc setBuffer:va offset:0 atIndex:0];
				[enc setBuffer:ia offset:0 atIndex:1];
				[enc setBuffer:d->cm_index[0] offset:0 atIndex:2];
				[enc setBytes:&d->cm_field[0] length:sizeof(CM_Field) atIndex:3];
				[enc setBytes:grid length:sizeof(grid) atIndex:4];
				[enc setBuffer:wf.v_bricks[s] offset:0 atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake(wf.num_v_bricks[s], 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 4)];
				if (wf.num_b_v_exc[s])
				{
					const uint32_t info[2] = {ts + off + (uint32_t)s, wf.num_b_v_exc[s]};
					[enc setComputePipelineState:psoExc];
					[enc setBuffer:va offset:0 atIndex:0];
					[enc setBuffer:wf.b_v_excites[s] offset:0 atIndex:1];
					[enc setBytes:grid length:sizeof(grid) atIndex:2];
					[enc setBytes:info length:sizeof(info) atIndex:3];
					[enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
				}
				if (wf.num_b_probes)
				{
					const uint32_t info[2] = {ts + off + (uint32_t)s, wf.num_b_probes};
					[enc setComputePipelineState:psoPrb];
					[enc setBuffer:va offset:0 atIndex:0];
					[enc setBuffer:wf.b_probes offset:0 atIndex:1];
					[enc setBytes:grid length:sizeof(grid) atIndex:2];
					[enc setBytes:info length:sizeof(info) atIndex:3];
					[enc dispatchThreads:MTLSizeMake(wf.num_b_probes, 1, 1) threadsPerThreadgroup:MTLSizeMake(wf.num_b_probes, 1, 1)];
				}
				// Current half-step s
				[enc setComputePipelineState:psoBI];
				[enc setBuffer:ia offset:0 atIndex:0];
				[enc setBuffer:va offset:0 atIndex:1];
				[enc setBuffer:d->cm_index[1] offset:0 atIndex:2];
				[enc setBytes:&d->cm_field[1] length:sizeof(CM_Field) atIndex:3];
				[enc setBytes:grid length:sizeof(grid) atIndex:4];
				[enc setBuffer:wf.i_bricks[s] offset:0 atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake(wf.num_i_bricks[s], 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 4)];
				if (wf.num_b_i_exc[s])
				{
					const uint32_t info[2] = {ts + off + (uint32_t)s, wf.num_b_i_exc[s]};
					[enc setComputePipelineState:psoExc];
					[enc setBuffer:ia offset:0 atIndex:0];
					[enc setBuffer:wf.b_i_excites[s] offset:0 atIndex:1];
					[enc setBytes:grid length:sizeof(grid) atIndex:2];
					[enc setBytes:info length:sizeof(info) atIndex:3];
					[enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
				}
			}
			// Copy S from (va, ia) -> (vb, ib)
			[enc setComputePipelineState:psoCopy];
			[enc setBuffer:va offset:0 atIndex:0];
			[enc setBuffer:ia offset:0 atIndex:1];
			[enc setBuffer:vb offset:0 atIndex:2];
			[enc setBuffer:ib offset:0 atIndex:3];
			[enc setBytes:grid length:sizeof(grid) atIndex:4];
			[enc setBuffer:wf.copy_bricks offset:0 atIndex:5];
			[enc dispatchThreadgroups:MTLSizeMake(wf.num_copy_bricks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 4)];
		}
		std::swap(va, vb);
		std::swap(ia, ib);
	}
}
