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
#include <atomic>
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

#include <unistd.h>

static uint64_t Fnv1a64(const void* data, size_t len, uint64_t h = 14695981039346656037ULL)
{
	const uint8_t* p = static_cast<const uint8_t*>(data);
	for (size_t i = 0; i < len; ++i)
	{
		h ^= p[i];
		h *= 1099511628211ULL;
	}
	return h;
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
		if (!binaryArchive)
		{
			if (@available(macOS 11.0, *))
			{
				const char* devName = [[device name] UTF8String];
				const char* osVer = [[[NSProcessInfo processInfo] operatingSystemVersionString] UTF8String];
				uint64_t h = Fnv1a64(METAL_CM_SOURCE, std::strlen(METAL_CM_SOURCE));
				if (devName) h = Fnv1a64(devName, std::strlen(devName), h);
				if (osVer) h = Fnv1a64(osVer, std::strlen(osVer), h);
				const char* tmpDir = getenv("TMPDIR");
				std::string base = (tmpDir && *tmpDir) ? std::string(tmpDir) : std::string("/tmp");
				if (!base.empty() && base.back() != '/') base += '/';
				char buf[64];
				snprintf(buf, sizeof(buf), "openems_metal_bin_%016llx.metallib", (unsigned long long)h);
				archivePath = base + buf;
				MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
				NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archivePath.c_str()]];
				if ([[NSFileManager defaultManager] fileExistsAtPath:url.path])
					bdesc.url = url;
				NSError* berr = nil;
				binaryArchive = [device newBinaryArchiveWithDescriptor:bdesc error:&berr];
				if (!binaryArchive && bdesc.url)
				{
					bdesc.url = nil;
					binaryArchive = [device newBinaryArchiveWithDescriptor:bdesc error:&berr];
				}
			}
		}
		id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:function]];
		if (!fn)
			throw std::runtime_error(std::string("GPU_Backend_Metal: kernel not found: ") + function);
		id<MTLComputePipelineState> pso = nil;
		if (binaryArchive)
		{
			if (@available(macOS 11.0, *))
			{
				MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
				desc.computeFunction = fn;
				desc.binaryArchives = @[binaryArchive];
				// First try loading from binary archive; on miss compile and persist atomically
				pso = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
				if (!pso)
				{
					error = nil;
					pso = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&error];
					if (pso && !archivePath.empty())
					{
						NSError* aerr = nil;
						if ([binaryArchive addComputePipelineFunctionsWithDescriptor:desc error:&aerr])
						{
							std::string tmpPath = archivePath + ".tmp." + std::to_string((long)getpid());
							NSURL* tmpUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmpPath.c_str()]];
							if ([binaryArchive serializeToURL:tmpUrl error:&aerr])
								std::rename(tmpPath.c_str(), archivePath.c_str());
							else
								std::remove(tmpPath.c_str());
						}
					}
				}
			}
		}
		if (!pso)
			pso = [device newComputePipelineStateWithFunction:fn error:&error];
		if (!pso)
			throw std::runtime_error(std::string("GPU_Backend_Metal: pipeline creation failed: ") + MetalError(error));
		pipelines[function] = pso;
		return pso;
	}
}

id<MTLCommandBuffer> Metal_Context::NewCommandBuffer()
{
	@autoreleasepool
	{
		id<MTLCommandBuffer> buffer = [queue commandBuffer];
		if (!buffer)
			throw std::runtime_error("GPU_Backend_Metal: command buffer allocation failed");
		return buffer;
	}
}

void Metal_Context::UseResources(id<MTLComputeCommandEncoder> encoder)
{
	if (resources.empty())
		return;
	std::vector<__unsafe_unretained id<MTLResource>> list(resources.begin(), resources.end());
	[encoder useResources:list.data() count:list.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
}

id<MTLComputeCommandEncoder> Metal_Context::Encoder()
{
	if (enc)
		return enc;
	// command buffer and encoder are autoreleased: without a pool they would pile up for a run
	@autoreleasepool
	{
		if (!cmd)
			cmd = NewCommandBuffer();
		// Each half step reads the previous one's results, in dispatch order.
		enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
		if (!enc)
		{
			cmd = nil;
			throw std::runtime_error("GPU_Backend_Metal: compute encoder allocation failed");
		}
		// the buffers the kernels reach through pointers in their arguments, in one call
		UseResources(enc);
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
		if (enc)
		{
			[enc endEncoding];
			enc = nil;
		}
		[cmd commit];
		pending = cmd;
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
	id<MTLCommandBuffer> committed = Commit();
	id<MTLCommandBuffer> wait = committed ? committed : pending;
	pending = nil;
	WaitForCommand(wait, "command buffer");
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

// A uniform mesh with three fluxes per stateful node needs just three compact
// update paths (lossless, lossy/PEC, UPML). Pack into 4 aligned float4s (64B)
// with bit 15 = flux and bit 14 = lossless (vv == 1). Graded meshes pack
// per-(combo, z) profile parameters into 5 aligned float4s (80B), preserving
// exact FP32 product order ((m * gxy) * prof.m) * gz.
namespace
{
struct PackedUpml
{
	float v0[4]; // scale0, scale1, scale2, vv0
	float v1[4]; // vv1,    vv2,    uvv0,   uvv1
	float v2[4]; // uvv2,   ufo0,   ufo1,   ufo2
	float v3[4]; // ufn0,   ufn1,   ufn2,   0
};
static_assert(sizeof(PackedUpml)==64, "Metal PackedUpml layout");

struct PackedGraded
{
	float v0[4]; // m0,   m1,   m2,   pm0
	float v1[4]; // pm1,  pm2,  vv0,  vv1
	float v2[4]; // vv2,  uvv0, uvv1, uvv2
	float v3[4]; // ufo0, ufo1, ufo2, ufn0
	float v4[4]; // ufn1, ufn2, 0,    0
};
static_assert(sizeof(PackedGraded)==80, "Metal PackedGraded layout");

bool PackUpmlCommon(const GPU_CellModel::Field& src, uint16_t* index, bool uniform,
                    std::vector<PackedUpml>& uTable, std::vector<PackedGraded>& gTable)
{
	const size_t nz = src.gz[0].size();
	const size_t pairs = src.combos.size()*nz;
	if (!nz || pairs > 4*1024*1024 || src.slotFloats!=3)
		return false;
	if (uniform)
	{
		for (int n=0; n<3; ++n)
		{
			for (float g : src.gxy[n])
				if (g!=src.gxy[n][0]) return false;
			for (float g : src.gz[n])
				if (g!=src.gz[n][0]) return false;
		}
	}

	std::vector<std::atomic<uint8_t>> used(pairs);
	for (size_t i=0; i<pairs; ++i)
		used[i].store(0, std::memory_order_relaxed);
	const size_t nLines = src.index.size()/nz;
	ParallelFor(nLines, AvailableThreads(), [&](unsigned int, size_t b, size_t e) {
		for (size_t l=b; l<e; ++l)
		{
			const uint16_t* row = index + l*nz;
			for (size_t z=0; z<nz; ++z)
				used[row[z]*nz+z].store(1, std::memory_order_relaxed);
		}
	});

	std::vector<uint16_t> remap(pairs, UINT16_MAX);
	for (size_t j=0; j<src.combos.size(); ++j)
	{
		const CM_Combo& c = src.combos[j];
		const bool state = (c.state & CM_STATE)!=0;
		bool profile = false;
		bool lossless = !state;
		for (int n=0; n<3; ++n)
		{
			if (state && ((c.cls[n]!=CM_UPML && c.cls[n]!=CM_UPML_PROFILE) || c.c[n].state!=n))
				return false;
			profile |= c.cls[n]==CM_UPML_PROFILE;
			if (!state && c.cls[n]!=CM_LOSSLESS && c.cls[n]!=CM_SKIP)
				lossless = false;
		}
		uint16_t first = UINT16_MAX;
		for (size_t z=0; z<nz; ++z)
		{
			if (!used[j*nz+z].load(std::memory_order_relaxed))
				continue;
			uint16_t& id = remap[j*nz+z];
			if (!profile && first!=UINT16_MAX)
			{
				id = first;
				continue;
			}
			const size_t nextId = uniform ? uTable.size() : gTable.size();
			if (nextId >= 32768)
				return false;
			first = id = (uint16_t)(nextId | (state ? 0x8000u : 0u));
			float m[3], pm[3] = {1.0f, 1.0f, 1.0f}, sc[3], vv[3], uvv[3] = {}, ufo[3] = {}, ufn[3] = {};
			for (int n=0; n<3; ++n)
			{
				m[n] = (c.cls[n]==CM_ZERO || c.cls[n]==CM_SKIP) ? 0.0f : c.m[n];
				vv[n] = c.cls[n]==CM_ZERO ? 0.0f : (c.cls[n]==CM_LOSSLESS || c.cls[n]==CM_SKIP ? 1.0f : c.vv[n]);
				if (c.cls[n]==CM_UPML_PROFILE)
				{
					const int64_t q = (int64_t)c.c[n].p0 + (int64_t)z;
					if (q<0 || (size_t)q>=src.profile[0].size()) return false;
					pm[n] = src.profile[0][q];
					vv[n] = src.profile[1][q];
					uvv[n] = src.profile[2][q];
					ufo[n] = src.profile[3][q];
					ufn[n] = src.profile[4][q];
				}
				else if (state)
				{
					uvv[n] = c.c[n].uvv;
					ufo[n] = c.c[n].ufo;
					ufn[n] = c.c[n].ufn;
				}
				if (uniform)
				{
					const float scale = m[n]*src.gxy[n][0];
					sc[n] = (c.cls[n]==CM_UPML_PROFILE ? (scale*pm[n]) : scale)*src.gz[n][0];
				}
			}
			if (uniform)
			{
				PackedUpml a = {{sc[0], sc[1], sc[2], vv[0]},
				                {vv[1], vv[2], uvv[0], uvv[1]},
				                {uvv[2], ufo[0], ufo[1], ufo[2]},
				                {ufn[0], ufn[1], ufn[2], 0.0f}};
				uTable.push_back(a);
			}
			else
			{
				PackedGraded a = {{m[0], m[1], m[2], pm[0]},
				                  {pm[1], pm[2], vv[0], vv[1]},
				                  {vv[2], uvv[0], uvv[1], uvv[2]},
				                  {ufo[0], ufo[1], ufo[2], ufn[0]},
				                  {ufn[1], ufn[2], 0.0f, 0.0f}};
				gTable.push_back(a);
			}
		}
	}
	ParallelFor(nLines, AvailableThreads(), [&](unsigned int, size_t b, size_t e) {
		for (size_t l=b; l<e; ++l)
		{
			uint16_t* row = index + l*nz;
			for (size_t z=0; z<nz; ++z)
				row[z] = remap[row[z]*nz+z];
		}
	});
	return true;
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
	const bool small = GPU_FieldIndex32(d->numCells);
	d->has_fast_x4 = small && index16;
	d->prefix_built = false;
	const uint32_t spx = (d->dim.nx + 3u) / 4u, spy = (d->dim.ny + 3u) / 4u, spz = (d->dim.nz + 3u) / 4u;
	d->sp_nx = spx; d->sp_ny = spy; d->sp_nz = spz;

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
	d->cm_g_axes = d->NewBuffer(d->wf_g_axes.size() * sizeof(float), d->wf_g_axes.data());

	struct HostWFProf { float m, vv, uvv, ufo, ufn; };
	struct HostWFUpmlCombo { float vv0, vv1, vv2, m0, m1, m2; int32_t p0, p1, p2; uint8_t flags0, flags1, flags2, state; };

	size_t total = d->wf_g_axes.size() * sizeof(float);
	for (int f=0; f<2; ++f)
	{
		const GPU_CellModel::Field& src = m.field[f];
		const std::vector<CM_Combo>& cbs = src.combos;
		CM_Field& F = d->cm_field[f];
		std::memset(&F, 0, sizeof(F));
		F.numSlots = src.numSlots;
		if (index16)
		{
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

		d->field_stateless[f] = (src.numSlots == 0);
		d->field_has_disp[f] = false;
		d->has_line_slot[f] = false;
		d->packed_upml[f] = false;
		d->packed_graded[f] = false;
		d->line_slot_split[f] = 0;
		bool canUpmlX4 = d->has_fast_x4 && (src.slotFloats <= 3);
		for (size_t i=0; i<cbs.size(); ++i)
		{
			for (int n=0; n<3; ++n)
			{
				const uint8_t cls = cbs[i].cls[n];
				if ((cls == CM_UPML || cls == CM_UPML_PROFILE) && cbs[i].c[n].state >= 3)
					canUpmlX4 = false;
				if (cls == CM_DISP)
				{
					d->field_has_disp[f] = true;
					canUpmlX4 = false;
				}
			}
		}
		d->has_upml_x4[f] = canUpmlX4;

		const size_t stateBytes = src.numSlots*src.slotFloats*sizeof(float);
		d->cm_state_bytes[f] = stateBytes;
		d->cm_slot_floats[f] = src.slotFloats;
		total += stateBytes;

		if (canUpmlX4)
		{
			// Private GPU storage for UPML state: avoids CPU page-fault zeroing in Init() and enables Apple GPU private memory optimizations
			const size_t stAlloc = std::max(stateBytes, (size_t)4);
			id<MTLBuffer> stBuf = [d->device newBufferWithLength:stAlloc options:MTLResourceStorageModePrivate];
			if (!stBuf)
				stBuf = d->NewBuffer(stateBytes);
			else
			{
				@autoreleasepool
				{
					if (d->ctx->enc) { [d->ctx->enc endEncoding]; d->ctx->enc = nil; }
					if (!d->ctx->cmd) d->ctx->cmd = [d->ctx->queue commandBuffer];
					id<MTLBlitCommandEncoder> blit = [d->ctx->cmd blitCommandEncoder];
					[blit fillBuffer:stBuf range:NSMakeRange(0, stAlloc) value:0];
					[blit endEncoding];
				}
			}
			d->cm_state[f] = stBuf;
			if (src.numSlots > 0)
			{
				// Check whether 3D slot[x,y,z] compresses losslessly into 2D lineSlot[x,y] = {baseLo, baseHi}
				const uint32_t nx = d->dim.nx, ny = d->dim.ny, nz = d->dim.nz;
				const uint32_t split = nz / 2u;
				std::vector<uint32_t> lineSlot(2 * (size_t)nx * ny, 0u);
				std::atomic<bool> ok(true);
				const uint32_t* sptr = src.slot.data();
				ParallelFor(nx, AvailableThreads(), [&](unsigned int, size_t x0, size_t x1) {
					for (size_t x = x0; x < x1 && ok.load(std::memory_order_relaxed); ++x)
					{
						for (uint32_t y = 0; y < ny; ++y)
						{
							const size_t base = (x * ny + y) * nz;
							bool hasLo = false, hasHi = false;
							uint32_t bLo = 0, bHi = 0;
							for (uint32_t z = 0; z < nz; ++z)
							{
								const uint32_t sl = sptr[base + z];
								if (sl == 0xffffffffu) continue;
								const uint32_t b = sl - z;
								if (z < split)
								{
									if (!hasLo) { bLo = b; hasLo = true; }
									else if (b != bLo) { ok.store(false, std::memory_order_relaxed); return; }
								}
								else
								{
									if (!hasHi) { bHi = b; hasHi = true; }
									else if (b != bHi) { ok.store(false, std::memory_order_relaxed); return; }
								}
							}
							lineSlot[2 * (x * ny + y) + 0] = bLo;
							lineSlot[2 * (x * ny + y) + 1] = bHi;
						}
					}
				});
				if (ok.load())
				{
					d->has_line_slot[f] = true;
					d->line_slot_split[f] = split;
					d->cm_line_slot[f] = d->NewBuffer(lineSlot.size() * sizeof(uint32_t), lineSlot.data());
					total += lineSlot.size() * sizeof(uint32_t);
					std::vector<PackedUpml> uPacked;
					std::vector<PackedGraded> gPacked;
					uint16_t* idxPtr = static_cast<uint16_t*>(BufferContents(d->cm_index[f]));
					if (PackUpmlCommon(src, idxPtr, true, uPacked, gPacked))
					{
						d->packed_upml[f] = true;
						const size_t pbytes = uPacked.size()*sizeof(PackedUpml);
						d->cm_upml_combos[f] = d->NewBuffer(pbytes, uPacked.data());
						total += pbytes;
					}
					else if (PackUpmlCommon(src, idxPtr, false, uPacked, gPacked))
					{
						d->packed_graded[f] = true;
						const size_t pbytes = gPacked.size()*sizeof(PackedGraded);
						d->cm_upml_combos[f] = d->NewBuffer(pbytes, gPacked.data());
						total += pbytes;
					}
				}
				else
				{
					d->cm_slot[f] = d->NewBuffer(src.slot.size() * sizeof(uint32_t), src.slot.data());
					total += src.slot.size() * sizeof(uint32_t);
				}
			}
			else
			{
				d->cm_slot[f] = d->NewBuffer(4);
			}

			if (!d->packed_upml[f] && !d->packed_graded[f])
			{
				std::vector<float> fast(std::max<size_t>(cbs.size(), 1) * 6, 0.0f);
				const size_t nProfBase = src.profile[0].size();
				std::vector<HostWFProf> profs;
				profs.reserve(nProfBase + cbs.size() * 3 + 1);
				for (size_t p=0; p<nProfBase; ++p)
					profs.push_back(HostWFProf{src.profile[0][p], src.profile[1][p], src.profile[2][p], src.profile[3][p], src.profile[4][p]});
				std::vector<HostWFUpmlCombo> ucombos(std::max<size_t>(cbs.size(), 1), HostWFUpmlCombo{1,1,1, 0,0,0, 0,0,0, 0,0,0, 0});
				for (size_t i=0; i<cbs.size(); ++i)
				{
					float* dst = fast.data() + i * 6;
					HostWFUpmlCombo& uc = ucombos[i];
					float* uvv[3] = {&uc.vv0, &uc.vv1, &uc.vv2};
					float* um[3]  = {&uc.m0,  &uc.m1,  &uc.m2};
					int32_t* up[3] = {&uc.p0, &uc.p1, &uc.p2};
					uint8_t* ufl[3] = {&uc.flags0, &uc.flags1, &uc.flags2};
					uint32_t upmlCnt = 0;
					bool exact012 = true;
					for (int n=0; n<3; ++n)
					{
						const uint8_t cls = cbs[i].cls[n];
						switch (cls)
						{
						case CM_LOSSLESS:
							dst[n] = 1.0f; dst[3+n] = cbs[i].m[n];
							*uvv[n] = 1.0f; *um[n] = cbs[i].m[n]; *up[n] = 0; *ufl[n] = 0;
							exact012 = false;
							break;
						case CM_LOSSY:
							dst[n] = cbs[i].vv[n]; dst[3+n] = cbs[i].m[n];
							*uvv[n] = cbs[i].vv[n]; *um[n] = cbs[i].m[n]; *up[n] = 0; *ufl[n] = 0;
							exact012 = false;
							break;
						case CM_ZERO:
							dst[n] = 0.0f; dst[3+n] = 0.0f;
							*uvv[n] = 0.0f; *um[n] = 0.0f; *up[n] = 0; *ufl[n] = 0;
							exact012 = false;
							break;
						case CM_UPML:
							dst[n] = 1.0f; dst[3+n] = 0.0f;
							if (cbs[i].c[n].state != (uint16_t)n) exact012 = false;
							*up[n] = (int32_t)profs.size();
							profs.push_back(HostWFProf{1.0f, cbs[i].vv[n], cbs[i].c[n].uvv, cbs[i].c[n].ufo, cbs[i].c[n].ufn});
							*uvv[n] = 1.0f; *um[n] = cbs[i].m[n];
							*ufl[n] = (uint8_t)(1u | ((cbs[i].c[n].state & 3u) << 2));
							++upmlCnt;
							break;
						case CM_UPML_PROFILE:
							dst[n] = 1.0f; dst[3+n] = 0.0f;
							if (cbs[i].c[n].state != (uint16_t)n) exact012 = false;
							*up[n] = cbs[i].c[n].p0;
							*uvv[n] = 1.0f; *um[n] = cbs[i].m[n];
							*ufl[n] = (uint8_t)(3u | ((cbs[i].c[n].state & 3u) << 2));
							++upmlCnt;
							break;
						default: // CM_SKIP
							dst[n] = 1.0f; dst[3+n] = 0.0f;
							*uvv[n] = 1.0f; *um[n] = 0.0f; *up[n] = 0; *ufl[n] = 0;
							exact012 = false;
							break;
						}
					}
					uc.state = (uint8_t)((cbs[i].state & (CM_STATE | CM_LOSSLESS3)) | ((upmlCnt == 3 && exact012) ? 4u : 0u));
				}
				if (profs.empty())
					profs.push_back(HostWFProf{0,0,0,0,0});
				d->cm_fast[f] = d->NewBuffer(fast.size() * sizeof(float), fast.data());
				d->cm_upml_combos[f] = d->NewBuffer(ucombos.size() * sizeof(HostWFUpmlCombo), ucombos.data());
				d->cm_upml_prof[f] = d->NewBuffer(profs.size() * sizeof(HostWFProf), profs.data());
				total += ucombos.size() * sizeof(HostWFUpmlCombo) + profs.size() * sizeof(HostWFProf);
			}
		}
		else
		{
			std::vector<float> fast(std::max<size_t>(cbs.size(), 1) * 6, 0.0f);
			for (size_t i=0; i<cbs.size(); ++i)
			{
				float* dst = fast.data() + i * 6;
				for (int n=0; n<3; ++n)
				{
					const uint8_t cls = cbs[i].cls[n];
					if (cls == CM_LOSSLESS)      { dst[n] = 1.0f; dst[3+n] = cbs[i].m[n]; }
					else if (cls == CM_LOSSY)    { dst[n] = cbs[i].vv[n]; dst[3+n] = cbs[i].m[n]; }
					else if (cls == CM_ZERO)     { dst[n] = 0.0f; dst[3+n] = 0.0f; }
					else                         { dst[n] = 1.0f; dst[3+n] = 0.0f; }
				}
			}
			d->cm_fast[f] = d->NewBuffer(fast.size() * sizeof(float), fast.data());
			auto res = [&](const auto& v) {total += v.size()*sizeof(v[0]); return d->NewResource(v.size()*sizeof(v[0]), v.empty() ? NULL : v.data());};
			F.combos = (const CM_Combo*)res(src.combos);
			F.slot = (const uint32_t*)res(src.slot);
			d->cm_slot[f] = d->ctx->resources.back();
			F.state = (float*)d->NewResource(stateBytes);   // zero
			d->cm_state[f] = d->ctx->resources.back();
			F.poles = (const CM_Pole*)res(src.poles);
			for (int q=0; q<5; ++q)
				F.profile[q] = (const float*)res(src.profile[q]);
			for (int n=0; n<3; ++n)
			{
				F.gxy[n] = (const float*)res(src.gxy[n]);
				F.gz[n] = (const float*)res(src.gz[n]);
			}
		}
		if (d->has_fast_x4 && !d->packed_upml[f])
		{
			// Stateless tiles and graded UPML both use the same line factors.
			const size_t nLines = (size_t)d->dim.nx * d->dim.ny;
			std::vector<float> gxy4(nLines * 4, 0.0f);
			for (size_t l = 0; l < nLines; ++l)
			{
				gxy4[4 * l + 0] = src.gxy[0][l];
				gxy4[4 * l + 1] = src.gxy[1][l];
				gxy4[4 * l + 2] = src.gxy[2][l];
			}
			d->cm_gxy[f] = d->NewBuffer(gxy4.size() * sizeof(float), gxy4.data());
			std::vector<float> gz3;
			gz3.reserve((size_t)3 * d->dim.nz);
			for (int n = 0; n < 3; ++n)
				gz3.insert(gz3.end(), src.gz[n].begin(), src.gz[n].end());
			d->cm_gz[f] = d->NewBuffer(gz3.size() * sizeof(float), gz3.data());
			total += gxy4.size() * sizeof(float) + gz3.size() * sizeof(float);
		}
		d->update[f] = nil;
		d->update_fast[f] = nil;
		d->update_uni[f] = nil;
		d->update_upml[f] = nil;
		if (g_settings.GetVerboseLevel()>0)
			std::cout << "GPU_Backend_Metal: cell model, " << (f ? "currents" : "voltages") << ": " << src.combos.size() << " combinations, "
			          << src.numSlots << " state slots of " << src.slotFloats << " floats, " << src.poles.size() << " poles"
			          << (d->packed_upml[f] ? " (packed UPML)" : d->packed_graded[f] ? " (packed graded UPML)" : d->has_line_slot[f] ? " (2D lineSlot)" : "") << std::endl;
	}
	if (g_settings.GetVerboseLevel()>0)
		std::cout << "GPU_Backend_Metal: cell model on the device, " << (total + 2*d->numCells*(index16 ? 2 : 4))/1048576
		          << " MiB, " << (index16 ? 16 : 32) << " bit node index" << std::endl;
	return true;
}

void GPU_Backend_Metal::Impl::BuildPrefixes()
{
	if (prefix_built)
		return;
	prefix_built = true;
	if (!wf_index16 || dim.nx < 8 || dim.ny < 8 || dim.nz < 8)
		return;
	const uint32_t nx = dim.nx, ny = dim.ny, nz = dim.nz;
	const uint32_t spx = sp_nx, spy = sp_ny, spz = sp_nz;
	const size_t px = spx + 1, py = spy + 1, pz = spz + 1;
	for (int f=0; f<2; ++f)
	{
		if (packed_upml[f] || packed_graded[f]) continue;   // remapped indices use the packed kernel for every box
		const std::vector<CM_Combo>& cbs = wf_combos[f];
		std::vector<uint8_t> isSt(cbs.size(), 0);
		for (size_t i=0; i<cbs.size(); ++i)
			if (cbs[i].state & CM_STATE)
				isSt[i] = 1;
		const uint16_t* idx = static_cast<const uint16_t*>(BufferContents(cm_index[f]));
		const size_t mid = ((size_t)(nx/2) * ny + (ny/2)) * nz + (nz/2);
		const uint16_t refId = idx[mid];
		const bool hasUni = (cbs[refId].state & CM_LOSSLESS3) != 0;
		has_uni_ref[f] = hasUni;
		if (hasUni)
			for (int n=0; n<3; ++n) uni_m[f][n] = cbs[refId].m[n];

		z_pml_lo[f] = 0; z_pml_hi[f] = nz;
		if (!field_stateless[f] && nz >= 32)
		{
			const size_t baseMid = ((size_t)(nx/2) * ny + (ny/2)) * nz;
			uint32_t zlo = 0;
			while (zlo < 24 && zlo < nz/3 && isSt[idx[baseMid + zlo]]) ++zlo;
			uint32_t zhi = nz;
			while (zhi > nz - 24 && zhi > (2*nz)/3 && isSt[idx[baseMid + zhi - 1]]) --zhi;
			zlo = (zlo + 3u) & ~3u;
			zhi = zhi & ~3u;
			if ((zlo > 0 || zhi < nz) && zhi > zlo + 16)
			{
				z_pml_lo[f] = zlo;
				z_pml_hi[f] = zhi;
			}
		}

		std::vector<uint32_t> prefSt, prefNu;
		if (!field_stateless[f]) prefSt.assign(px * py * pz, 0);
		if (hasUni) prefNu.assign(px * py * pz, 0);
		if (!prefSt.empty() || !prefNu.empty())
		{
			ParallelFor(spx, AvailableThreads(), [&](unsigned int, size_t bx0, size_t bx1) {
				for (size_t bx=bx0; bx<bx1; ++bx)
				{
					const uint32_t x0 = (uint32_t)(bx*4), x1 = std::min(nx, x0+4);
					for (uint32_t by=0; by<spy; ++by)
					{
						const uint32_t y0 = by*4, y1 = std::min(ny, y0+4);
						for (uint32_t bz=0; bz<spz; ++bz)
						{
							const uint32_t z0 = bz*4, z1 = std::min(nz, z0+4);
							uint32_t anySt = 0, anyNu = 0;
							for (uint32_t x=x0; x<x1; ++x)
								for (uint32_t y=y0; y<y1; ++y)
								{
									const size_t base = ((size_t)x * ny + y) * nz;
									for (uint32_t z=z0; z<z1; ++z)
									{
										const uint16_t id = idx[base + z];
										if (isSt[id]) anySt = 1;
										if (id != refId) anyNu = 1;
									}
								}
							const size_t off = ((bx+1)*py + (by+1))*pz + (bz+1);
							if (!prefSt.empty()) prefSt[off] = anySt;
							if (!prefNu.empty()) prefNu[off] = anyNu;
						}
					}
				}
			});
			auto build3D = [&](std::vector<uint32_t>& p) {
				for (size_t x=1; x<px; ++x)
					for (size_t y=1; y<py; ++y)
						for (size_t z=1; z<pz; ++z)
							p[(x*py + y)*pz + z] += p[((x-1)*py + y)*pz + z] + p[(x*py + (y-1))*pz + z] + p[(x*py + y)*pz + (z-1)]
							                      - p[((x-1)*py + (y-1))*pz + z] - p[((x-1)*py + y)*pz + (z-1)] - p[(x*py + (y-1))*pz + (z-1)]
							                      + p[((x-1)*py + (y-1))*pz + (z-1)];
			};
			if (!prefSt.empty()) { build3D(prefSt); state_prefix[f].swap(prefSt); }
			if (!prefNu.empty()) { build3D(prefNu); nonuni_prefix[f].swap(prefNu); }
		}
	}
}

void GPU_Backend_Metal::Update(bool voltages, const Engine_Box& box)
{
	CM_Box b;
	if (!GPU_UpdateBox(box, d->dim.nx, d->dim.ny, d->dim.nz, b))
		return;
	if (voltages && d->wf.slc_upml)
	{
		// a single timestep between the calls of RunWavefront()
		++d->wf.now;
		++d->wf.batch;
	}
	if (!d->prefix_built)
		d->BuildPrefixes();
	const int f = voltages ? 0 : 1;
	const uint32_t grid[3] = {d->dim.nx, d->dim.ny, d->dim.nz};   // CM_Grid
	const size_t py = d->sp_ny + 1, pz = d->sp_nz + 1;
	auto queryPrefix = [&](const std::vector<uint32_t>& P, const CM_Box& q) -> uint32_t {
		const uint32_t x0 = q.x0 / 4u, x1 = (q.x1 + 3u) / 4u;
		const uint32_t y0 = q.y0 / 4u, y1 = (q.y1 + 3u) / 4u;
		const uint32_t z0 = q.z0 / 4u, z1 = (q.z1 + 3u) / 4u;
		return P[(x1*py + y1)*pz + z1] - P[(x0*py + y1)*pz + z1] - P[(x1*py + y0)*pz + z1] - P[(x1*py + y1)*pz + z0]
		     + P[(x0*py + y0)*pz + z1] + P[(x0*py + y1)*pz + z0] + P[(x1*py + y0)*pz + z0] - P[(x0*py + y0)*pz + z0];
	};

	id<MTLComputeCommandEncoder> enc = d->Encoder();

	auto dispatchSubBox = [&](const CM_Box& sb) {
		if (sb.x1 <= sb.x0 || sb.y1 <= sb.y0 || sb.z1 <= sb.z0) return;
		const bool canX4 = d->has_fast_x4 && (sb.x1 - sb.x0 >= 4u);
		const bool isUni = canX4 && d->has_uni_ref[f] && !d->nonuni_prefix[f].empty() && (queryPrefix(d->nonuni_prefix[f], sb) == 0u);
		if (isUni)
		{
			if (!d->update_uni[f])
				d->update_uni[f] = d->Pipeline(voltages ? "cm_voltages16_uni_x4" : "cm_currents16_uni_x4");
			const float m3[4] = {d->uni_m[f][0], d->uni_m[f][1], d->uni_m[f][2], 0.0f};
			[enc setComputePipelineState:d->update_uni[f]];
			[enc setBuffer:(voltages ? d->volt : d->curr) offset:0 atIndex:0];
			[enc setBuffer:(voltages ? d->curr : d->volt) offset:0 atIndex:1];
			[enc setBytes:m3 length:sizeof(m3) atIndex:2];
			[enc setBytes:grid length:sizeof(grid) atIndex:3];
			[enc setBytes:&sb length:sizeof(CM_Box) atIndex:4];
			[enc setBuffer:d->cm_gxy[f] offset:0 atIndex:5];
			[enc setBuffer:d->cm_gz[f] offset:0 atIndex:6];
			const size_t ni = sb.z1 - sb.z0, nj = sb.y1 - sb.y0, nk = ((sb.x1 - sb.x0) + 3u) / 4u;
			const NSUInteger h = std::max<NSUInteger>(1, std::min<NSUInteger>(8, nj));
			[enc dispatchThreadgroups:MTLSizeMake((ni + 31u) / 32u, (nj + h - 1u) / h, nk)
			    threadsPerThreadgroup:MTLSizeMake(32, h, 1)];
			return;
		}
		const bool isFast = canX4 && (d->field_stateless[f] || (!d->state_prefix[f].empty() && queryPrefix(d->state_prefix[f], sb) == 0u));
		if (isFast)
		{
			if (!d->update_fast[f])
				d->update_fast[f] = d->Pipeline(voltages ? "cm_voltages16_fast_x4" : "cm_currents16_fast_x4");
			[enc setComputePipelineState:d->update_fast[f]];
			[enc setBuffer:(voltages ? d->volt : d->curr) offset:0 atIndex:0];
			[enc setBuffer:(voltages ? d->curr : d->volt) offset:0 atIndex:1];
			[enc setBuffer:d->cm_index[f] offset:0 atIndex:2];
			[enc setBytes:grid length:sizeof(grid) atIndex:3];
			[enc setBytes:&sb length:sizeof(CM_Box) atIndex:4];
			[enc setBuffer:d->cm_fast[f] offset:0 atIndex:5];
			[enc setBuffer:d->cm_gxy[f] offset:0 atIndex:6];
			[enc setBuffer:d->cm_gz[f] offset:0 atIndex:7];
			const size_t ni = sb.z1 - sb.z0, nj = sb.y1 - sb.y0, nk = ((sb.x1 - sb.x0) + 3u) / 4u;
			const NSUInteger h = std::max<NSUInteger>(1, std::min<NSUInteger>(8, nj));
			[enc dispatchThreadgroups:MTLSizeMake((ni + 31u) / 32u, (nj + h - 1u) / h, nk)
			    threadsPerThreadgroup:MTLSizeMake(32, h, 1)];
			return;
		}
		if (d->has_upml_x4[f])
		{
			const bool useLS = d->has_line_slot[f];
			if (!d->update_upml[f])
				d->update_upml[f] = d->Pipeline(d->packed_upml[f] ? (f == 0 ? "packed_voltage" : "packed_current")
					: d->packed_graded[f] ? (f == 0 ? "packed_graded_voltage" : "packed_graded_current")
					: useLS ? (voltages ? "cm_voltages16_upml_ls_x4" : "cm_currents16_upml_ls_x4")
					: (voltages ? "cm_voltages16_upml_x4" : "cm_currents16_upml_x4"));
			[enc setComputePipelineState:d->update_upml[f]];
			d->BindUpml(enc, f);
			[enc setBytes:grid length:sizeof(grid) atIndex:3];
			[enc setBytes:&sb length:sizeof(CM_Box) atIndex:4];
			d->DispatchUpml(enc, sb);
			return;
		}
		if (!d->update[f])
		{
			const bool small = GPU_FieldIndex32(d->numCells);
			const bool index16 = d->wf_index16;
			d->update[f] = d->Pipeline(voltages
				? (small ? (index16 ? "cm_voltages16" : "cm_voltages32") : (index16 ? "cm_voltages16_wide" : "cm_voltages32_wide"))
				: (small ? (index16 ? "cm_currents16" : "cm_currents32") : (index16 ? "cm_currents16_wide" : "cm_currents32_wide")));
		}
		id<MTLComputePipelineState> pso = d->update[f];
		[enc setComputePipelineState:pso];
		[enc setBuffer:(voltages ? d->volt : d->curr) offset:0 atIndex:0];
		[enc setBuffer:(voltages ? d->curr : d->volt) offset:0 atIndex:1];
		[enc setBuffer:d->cm_index[f] offset:0 atIndex:2];
		[enc setBytes:&d->cm_field[f] length:sizeof(CM_Field) atIndex:3];
		[enc setBytes:grid length:sizeof(grid) atIndex:4];
		[enc setBytes:&sb length:sizeof(CM_Box) atIndex:5];
		d->Dispatch(pso, sb.z1-sb.z0, sb.y1-sb.y0, sb.x1-sb.x0);
	};

	// Split across Z-PML shell boundaries only on deep Z grids (>= 128) where narrow Z-PML slabs don't waste SIMD lanes
	const uint32_t zlo = d->z_pml_lo[f], zhi = d->z_pml_hi[f];
	if (d->dim.nz >= 128 && d->has_fast_x4 && !d->field_stateless[f] && (zlo > 0 || zhi < d->dim.nz) && b.z0 < zhi && b.z1 > zlo)
	{
		CM_Box mid = b;
		mid.z0 = std::max(b.z0, zlo);
		mid.z1 = std::min(b.z1, zhi);
		if (!d->state_prefix[f].empty() && mid.z1 > mid.z0 && queryPrefix(d->state_prefix[f], mid) == 0u)
		{
			if (b.z0 < mid.z0) { CM_Box lo = b; lo.z1 = mid.z0; dispatchSubBox(lo); }
			dispatchSubBox(mid);
			if (b.z1 > mid.z1) { CM_Box hi = b; hi.z0 = mid.z1; dispatchSubBox(hi); }
			return;
		}
	}
	dispatchSubBox(b);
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
	id<MTLCommandBuffer> cmd = d->ctx->Commit();
	id<MTLCommandBuffer> wait = cmd ? cmd : d->ctx->pending;
	d->ctx->pending = nil;
	if (wait && d->wf.slc_upml)
	{
		try
		{
			d->EncodeAhead();   // while the device runs this batch
		}
		catch (...)
		{
			// The submitted batch still owns the shared fields on failure.
			WaitForCommand(wait, "command buffer");
			throw;
		}
	}
	WaitForCommand(wait, "command buffer");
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
	id<MTLCommandBuffer> cmd = d->ctx->Commit();
	d->ctx->pending = nil;
	if (cmd && d->wf.slc_upml)
	{
		try
		{
			d->EncodeAhead();   // overlap next batch encoding with the energy+FDTD command buffer
		}
		catch (...)
		{
			WaitForCommand(cmd, "command buffer");
			throw;
		}
	}
	WaitForCommand(cmd, "command buffer");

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
	uint32_t exc_off, exc_cnt, prb_off, prb_cnt;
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
	uint64_t numSlotsV, numSlotsI;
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
		default:          *vv[n] = 1.0f; *mm[n] = 0.0f; break;
		}
	}
	return out;
}

static uint32_t LoadLen(uint32_t a0, uint32_t a1, uint32_t N, uint32_t kmax)
{
	const uint32_t lo = (a0 >= kmax) ? (a0 - kmax) : 0u;
	const uint32_t hi = std::min(N, a1 + kmax);
	return hi - lo;
}

static std::vector<std::pair<uint32_t, uint32_t>> SplitSpan(uint32_t a0, uint32_t a1, uint32_t N, uint32_t T, uint32_t kmax)
{
	std::vector<std::pair<uint32_t, uint32_t>> out;
	if (a1 <= a0) return out;
	if (LoadLen(a0, a1, N, kmax) <= T)
	{
		out.push_back({a0, a1});
		return out;
	}
	const uint32_t innerMax = (T > 2u * kmax) ? (T - 2u * kmax) : 1u;
	const uint32_t len = a1 - a0;
	uint32_t cnt = std::max(2u, (len + innerMax - 1u) / innerMax);
	while (true)
	{
		out.clear();
		bool ok = true;
		for (uint32_t i = 0; i < cnt; ++i)
		{
			const uint32_t s0 = a0 + (uint32_t)(((uint64_t)i * len) / cnt);
			const uint32_t s1 = a0 + (uint32_t)(((uint64_t)(i + 1) * len) / cnt);
			if (LoadLen(s0, s1, N, kmax) > T) { ok = false; break; }
			out.push_back({s0, s1});
		}
		if (ok || cnt >= len) break;
		++cnt;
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
	const bool anyDisp = d->field_has_disp[0] || d->field_has_disp[1];
	if (anyDisp)
		return 0;
	const bool anyUpml = d->wf_has_state;
	const uint32_t nx = d->dim.nx, ny = d->dim.ny, nz = d->dim.nz;
	if (nx < 24 || ny < 24 || nz < 24)
		return 0;

	// UPML-only models: Concurrent Anti-Diagonal SLC-Parallelogram Engine!
	// Zero trials, zero ping-pong VRAM, 2D lineSlot addressing, full-batch k depth (up to 18+ steps),
	// concurrent anti-diagonal execution inside a single MTLDispatchTypeConcurrent encoder!
	if (anyUpml)
	{
		if (!(d->has_upml_x4[0] && d->has_upml_x4[1]))
			return 0;

		Impl::Wavefront& wf = d->wf;
		const double stateFrac = (double)(d->cm_field[0].numSlots + d->cm_field[1].numSlots) / std::max<double>(2.0 * d->numCells, 1.0);
		const double slotBytes = (d->has_line_slot[0] ? 0.0 : 4.0) + (d->has_line_slot[1] ? 0.0 : 4.0);
		const double cellBytes = 28.0 + 24.0 * stateFrac + slotBytes;
		const double totalMiB = (double)d->numCells * cellBytes / 1048576.0;

		// Choose (nxT, nyT) with X-first contiguous slabs sized for Apple Silicon L2 residency (~11.5 MiB/slab).
		uint32_t nxT = 1, nyT = 1;
		if (totalMiB > 14.0)
		{
			const double targetSlabMiB = 11.5;
			const uint32_t needX = (uint32_t)std::ceil(totalMiB / targetSlabMiB);
			const uint32_t maxTx = std::max(1u, nx / 20u);
			if (needX <= maxTx)
			{
				nxT = needX;
				nyT = 1;
			}
			else
			{
				nxT = maxTx;
				const uint32_t maxTy = std::max(1u, ny / 20u);
				nyT = std::min(maxTy, (uint32_t)std::ceil(totalMiB / (targetSlabMiB * (double)nxT)));
			}
		}

		wf.slc_bx.clear();
		wf.slc_by.clear();
		for (uint32_t i = 0; i <= nxT; ++i)
			wf.slc_bx.push_back((uint32_t)(((uint64_t)i * nx) / nxT));
		for (uint32_t i = 0; i <= nyT; ++i)
			wf.slc_by.push_back((uint32_t)(((uint64_t)i * ny) / nyT));

		wf.slc_exc_v.clear();
		wf.slc_exc_i.clear();
		std::vector<WF_Excite> wEV, wEI;
		for (const GPU_WavefrontExcite& e : excites)
		{
			if (e.comp < 3u)
			{
				wf.slc_exc_v.push_back(e);
				wEV.push_back(WF_Excite{e.x, e.y, e.z, e.comp, e.amp, e.delay, e.length, e.period, (uint64_t)e.signal});
			}
			else
			{
				wf.slc_exc_i.push_back(e);
				wEI.push_back(WF_Excite{e.x, e.y, e.z, e.comp, e.amp, e.delay, e.length, e.period, (uint64_t)e.signal});
			}
		}
		wf.slc_prb = probes;
		std::vector<WF_Probe> wPr;
		for (const GPU_WavefrontProbe& p : probes)
			wPr.push_back(WF_Probe{p.x, p.y, p.z, p.comp, p.length, 0, (uint64_t)p.records});

		if (!wEV.empty()) wf.slc_exc_v_buf = d->NewBuffer(wEV.size() * sizeof(WF_Excite), wEV.data());
		if (!wEI.empty()) wf.slc_exc_i_buf = d->NewBuffer(wEI.size() * sizeof(WF_Excite), wEI.data());
		if (!wPr.empty()) wf.slc_prb_buf   = d->NewBuffer(wPr.size() * sizeof(WF_Probe), wPr.data());

		// Pre-warm only the exact kernels needed
		for (int f = 0; f < 2; ++f)
		{
			const bool useLS = d->has_line_slot[f];
			if (!d->update_upml[f])
				d->update_upml[f] = d->Pipeline(d->packed_upml[f] ? (f == 0 ? "packed_voltage" : "packed_current")
					: d->packed_graded[f] ? (f == 0 ? "packed_graded_voltage" : "packed_graded_current")
					: useLS ? (f == 0 ? "cm_voltages16_upml_ls_x4" : "cm_currents16_upml_ls_x4")
					: (f == 0 ? "cm_voltages16_upml_x4" : "cm_currents16_upml_x4"));
		}
		if (!wEV.empty() || !wEI.empty()) d->Pipeline("wf_slc_exc");
		if (!wPr.empty()) d->Pipeline("wf_slc_prb");

		wf.active = true;
		wf.slc_upml = true;
		wf.index16 = true;
		wf.hasState = true;
		wf.kmax = 4; // return >=4 so Engine_GPU delegates every batch of >=4 steps to RunWavefront
		if (g_settings.GetVerboseLevel()>0)
			std::cout << "GPU_Backend_Metal: SLC anti-diagonal UPML (" << nxT << "x" << nyT << " tiles, "
			          << (nxT + nyT - 1) << " diagonals, ~" << (int)totalMiB << " MiB working set)" << std::endl;
		return wf.kmax;
	}

	// Pure stateless models: Single-Dispatch 2.5D Wavefront (K=2..4)
	const std::vector<CM_Combo>& cV = d->wf_combos[0];
	const std::vector<CM_Combo>& cI = d->wf_combos[1];

	const size_t fbytes = 3 * d->numCells * sizeof(float);
	const uint64_t maxWS = [d->device recommendedMaxWorkingSetSize];
	if (maxWS > 0 && (2 * fbytes) > maxWS / 2)
		return 0;

	unsigned int kmax = 4;
	{
		const uint32_t tgs3 = ((ny + 25) / 26) * ((nz + 25) / 26);
		const uint32_t tgs4 = ((ny + 23) / 24) * ((nz + 23) / 24);
		const double w3 = (double)((tgs3 + 31) / 32) / 3.0;
		const double w4 = (double)((tgs4 + 31) / 32) / 4.0;
		if (w3 <= w4 * 1.02)
			kmax = 3;
	}

	const uint16_t* idxV = static_cast<const uint16_t*>(BufferContents(d->cm_index[0]));
	const uint16_t* idxI = static_cast<const uint16_t*>(BufferContents(d->cm_index[1]));

	const auto ySpans = SplitSpan(0, ny, ny, 32u, kmax);
	const auto zSpans = SplitSpan(0, nz, nz, 32u, kmax);
	std::vector<std::pair<uint32_t, uint32_t>> xSpans;
	const uint32_t xChunk = (nx <= 128) ? 32u : nx;
	const uint32_t nxc = std::max(1u, (nx + xChunk - 1u) / xChunk);
	for (uint32_t i = 0; i < nxc; ++i)
		xSpans.push_back({(uint32_t)(((uint64_t)i * nx) / nxc), (uint32_t)(((uint64_t)(i + 1) * nx) / nxc)});

	std::vector<float> gUniform = d->wf_g_axes;
	float refMV[3] = {0, 0, 0}, refMI[3] = {0, 0, 0};
	bool hasRefUniform = false;
	uint16_t refIdV = 0, refIdI = 0;
	{
		const size_t mid = ((size_t)(nx/2) * ny + (ny/2)) * nz + (nz/2);
		refIdV = idxV[mid]; refIdI = idxI[mid];
		const CM_Combo& rv = cV[refIdV];
		const CM_Combo& ri = cI[refIdI];
		if ((rv.state & CM_LOSSLESS3) && (ri.state & CM_LOSSLESS3))
		{
			hasRefUniform = true;
			for (int c=0; c<3; ++c) { refMV[c] = rv.m[c]; refMI[c] = ri.m[c]; }
			float* gxv = gUniform.data();
			float* gyv = gxv + 3 * nx;
			float* gzv = gyv + 3 * ny;
			float* gxi = gzv + 3 * nz;
			float* gyi = gxi + 3 * nx;
			float* gzi = gyi + 3 * ny;
			auto detectFaceScale = [&](bool isI, int axis, uint32_t plane, int comp) -> float {
				const uint16_t* idx = isI ? idxI : idxV;
				const std::vector<CM_Combo>& cb = isI ? cI : cV;
				const float rm = isI ? refMI[comp] : refMV[comp];
				uint32_t sx = (axis == 0) ? plane : nx / 2;
				uint32_t sy = (axis == 1) ? plane : ny / 2;
				uint32_t sz = (axis == 2) ? plane : nz / 2;
				const CM_Combo& sample = cb[idx[((size_t)sx * ny + sy) * nz + sz]];
				const uint8_t cls = sample.cls[comp];
				if (cls == CM_ZERO || cls == CM_SKIP) return 0.0f;
				if (cls == CM_LOSSLESS && rm != 0.0f)
					return (sample.m[comp] == rm) ? 1.0f : (sample.m[comp] / rm);
				return 1.0f;
			};
			for (int c=0; c<3; ++c)
			{
				gxv[c*nx + 0]      *= detectFaceScale(false, 0, 0,    c);
				gxv[c*nx + nx - 1] *= detectFaceScale(false, 0, nx-1, c);
				gyv[c*ny + 0]      *= detectFaceScale(false, 1, 0,    c);
				gyv[c*ny + ny - 1] *= detectFaceScale(false, 1, ny-1, c);
				gzv[c*nz + 0]      *= detectFaceScale(false, 2, 0,    c);
				gzv[c*nz + nz - 1] *= detectFaceScale(false, 2, nz-1, c);
				gxi[c*nx + 0]      *= detectFaceScale(true,  0, 0,    c);
				gxi[c*nx + nx - 2] *= detectFaceScale(true,  0, nx-2, c);
				gyi[c*ny + 0]      *= detectFaceScale(true,  1, 0,    c);
				gyi[c*ny + ny - 2] *= detectFaceScale(true,  1, ny-2, c);
				gzi[c*nz + 0]      *= detectFaceScale(true,  2, 0,    c);
				gzi[c*nz + nz - 2] *= detectFaceScale(true,  2, nz-2, c);
			}
		}
	}

	const float* gOrig = d->wf_g_axes.data();
	const float* gU = gUniform.data();
	auto checkFaceExact = [&](bool isI, uint32_t x, uint32_t y, uint32_t z, const CM_Combo& cb) -> bool {
		const size_t base = isI ? 3 * (nx + ny + nz) : 0;
		const float* rm = isI ? refMI : refMV;
		const float* gxO = gOrig + base;
		const float* gyO = gxO + 3 * nx;
		const float* gzO = gyO + 3 * ny;
		const float* gxU = gU + base;
		const float* gyU = gxU + 3 * nx;
		const float* gzU = gyU + 3 * ny;
		for (int c=0; c<3; ++c)
		{
			const uint8_t cls = cb.cls[c];
			const float uFactor = rm[c] * (gxU[c*nx + x] * (gyU[c*ny + y] * gzU[c*nz + z]));
			if (cls == CM_ZERO || cls == CM_SKIP)
			{
				if (uFactor != 0.0f) return false;
			}
			else if (cls == CM_LOSSLESS)
			{
				const float oFactor = cb.m[c] * (gxO[c*nx + x] * (gyO[c*ny + y] * gzO[c*nz + z]));
				if (uFactor != oFactor) return false;
			}
			else
				return false;
		}
		return true;
	};

	std::vector<WF_Tile> uniformTiles, branchlessTiles, branchlessExcTiles;
	std::vector<WF_Excite> tileExc;
	std::vector<WF_Probe> tilePrb;

	auto attachExcPrb = [&](WF_Tile& tile) {
		const uint32_t lx0 = (tile.x0 >= kmax) ? tile.x0 - kmax : 0, lx1 = std::min(nx, tile.x1 + kmax);
		const uint32_t ly0 = (tile.y0 >= kmax) ? tile.y0 - kmax : 0, ly1 = std::min(ny, tile.y1 + kmax);
		const uint32_t lz0 = (tile.z0 >= kmax) ? tile.z0 - kmax : 0, lz1 = std::min(nz, tile.z1 + kmax);
		tile.exc_off = (uint32_t)tileExc.size();
		for (const GPU_WavefrontExcite& e : excites)
			if (e.x >= lx0 && e.x < lx1 && e.y >= ly0 && e.y < ly1 && e.z >= lz0 && e.z < lz1)
				tileExc.push_back(WF_Excite{e.x, e.y, e.z, e.comp, e.amp, e.delay, e.length, e.period, (uint64_t)e.signal});
		tile.exc_cnt = (uint32_t)tileExc.size() - tile.exc_off;
		tile.prb_off = (uint32_t)tilePrb.size();
		for (const GPU_WavefrontProbe& p : probes)
			if (p.x >= tile.x0 && p.x < tile.x1 && p.y >= tile.y0 && p.y < tile.y1 && p.z >= tile.z0 && p.z < tile.z1)
				tilePrb.push_back(WF_Probe{p.x, p.y, p.z, p.comp, p.length, 0, (uint64_t)p.records});
		tile.prb_cnt = (uint32_t)tilePrb.size() - tile.prb_off;
	};

	for (const auto& ys : ySpans)
		for (const auto& zs : zSpans)
			for (const auto& xs : xSpans)
			{
				const uint32_t x0 = xs.first, x1 = xs.second, y0 = ys.first, y1 = ys.second, z0 = zs.first, z1 = zs.second;
				const uint32_t lx0 = (x0 >= kmax) ? x0 - kmax : 0, lx1 = std::min(nx, x1 + kmax);
				const uint32_t ly0 = (y0 >= kmax) ? y0 - kmax : 0, ly1 = std::min(ny, y1 + kmax);
				const uint32_t lz0 = (z0 >= kmax) ? z0 - kmax : 0, lz1 = std::min(nz, z1 + kmax);
				bool isUniform = hasRefUniform;
				for (uint32_t x=lx0; x<lx1 && isUniform; ++x)
				{
					const bool xBnd = (x == 0 || x >= nx - 2);
					for (uint32_t y=ly0; y<ly1 && isUniform; ++y)
					{
						const bool xyBnd = xBnd || (y == 0 || y >= ny - 2);
						const size_t base = ((size_t)x * ny + y) * nz;
						for (uint32_t z=lz0; z<lz1; ++z)
						{
							const uint16_t iv = idxV[base + z], ii = idxI[base + z];
							if (!xyBnd && z > 0 && z < nz - 2)
							{
								if (iv != refIdV || ii != refIdI) { isUniform = false; break; }
							}
							else
							{
								if (!checkFaceExact(false, x, y, z, cV[iv])) { isUniform = false; break; }
								if (x < nx - 1 && y < ny - 1 && z < nz - 1 && !checkFaceExact(true, x, y, z, cI[ii])) { isUniform = false; break; }
							}
						}
					}
				}
				WF_Tile tile = {x0, x1, y0, y1, z0, z1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
				attachExcPrb(tile);
				if (isUniform)
				{
					tile.mv0 = refMV[0]; tile.mv1 = refMV[1]; tile.mv2 = refMV[2];
					tile.mi0 = refMI[0]; tile.mi1 = refMI[1]; tile.mi2 = refMI[2];
					uniformTiles.push_back(tile);
				}
				else if (tile.exc_cnt || tile.prb_cnt)
					branchlessExcTiles.push_back(tile);
				else
					branchlessTiles.push_back(tile);
			}

	Impl::Wavefront& wf = d->wf;
	wf.volt2 = [d->device newBufferWithLength:fbytes options:MTLResourceStorageModePrivate];
	wf.curr2 = wf.volt2 ? [d->device newBufferWithLength:fbytes options:MTLResourceStorageModePrivate] : nil;
	if (!wf.curr2)
	{
		ReleaseWavefront();
		return 0;
	}
	wf.g_axes = d->cm_g_axes;
	wf.g_axes_uniform = d->NewBuffer(gUniform.size() * sizeof(float), gUniform.data());
	if (!branchlessTiles.empty() || !branchlessExcTiles.empty())
	{
		std::vector<WF_BranchlessCombo> bV(cV.size()), bI(cI.size());
		for (size_t i=0; i<cV.size(); ++i) bV[i] = MakeBranchlessCombo(cV[i]);
		for (size_t i=0; i<cI.size(); ++i) bI[i] = MakeBranchlessCombo(cI[i]);
		wf.combosV = d->NewBuffer(bV.size() * sizeof(WF_BranchlessCombo), bV.data());
		wf.combosI = d->NewBuffer(bI.size() * sizeof(WF_BranchlessCombo), bI.data());
	}
	wf.num_uniform = (uint32_t)uniformTiles.size();
	wf.num_branchless = (uint32_t)branchlessTiles.size();
	wf.num_branchless_exc = (uint32_t)branchlessExcTiles.size();
	if (wf.num_uniform)
		wf.uniform_tiles = d->NewBuffer(uniformTiles.size() * sizeof(WF_Tile), uniformTiles.data());
	if (wf.num_branchless)
		wf.branchless_tiles = d->NewBuffer(branchlessTiles.size() * sizeof(WF_Tile), branchlessTiles.data());
	if (wf.num_branchless_exc)
		wf.branchless_exc_tiles = d->NewBuffer(branchlessExcTiles.size() * sizeof(WF_Tile), branchlessExcTiles.data());

	wf.num_exc = (uint32_t)tileExc.size();
	wf.excites_buf = d->NewBuffer(std::max<size_t>(tileExc.size(), 1) * sizeof(WF_Excite), tileExc.empty() ? NULL : tileExc.data());
	wf.num_probes = (uint32_t)tilePrb.size();
	wf.probes_buf = d->NewBuffer(std::max<size_t>(tilePrb.size(), 1) * sizeof(WF_Probe), tilePrb.empty() ? NULL : tilePrb.data());

	if (wf.num_uniform) { d->Pipeline("wf_uniform_k2"); if (kmax>=3) d->Pipeline("wf_uniform_k3"); if (kmax>=4) d->Pipeline("wf_uniform_k4"); }
	if (wf.num_branchless) { d->Pipeline("wf_branchless_k2"); if (kmax>=3) d->Pipeline("wf_branchless_k3"); if (kmax>=4) d->Pipeline("wf_branchless_k4"); }
	if (wf.num_branchless_exc) { d->Pipeline("wf_branchless_exc_k2"); if (kmax>=3) d->Pipeline("wf_branchless_exc_k3"); if (kmax>=4) d->Pipeline("wf_branchless_exc_k4"); }

	wf.active = true;
	wf.slc_upml = false;
	wf.index16 = true;
	wf.hasState = false;
	wf.kmax = kmax;
	if (g_settings.GetVerboseLevel()>0)
		std::cout << "GPU_Backend_Metal: wavefront K<=" << kmax << " (" << wf.num_uniform << " uniform, " << wf.num_branchless
		          << " branchless, " << wf.num_branchless_exc << " exc tiles)" << std::endl;
	return kmax;
}

void GPU_Backend_Metal::Impl::EncodeSlabs(id<MTLCommandBuffer> cmd, unsigned int ts, unsigned int steps)
{
	const uint32_t nx = dim.nx, ny = dim.ny, nz = dim.nz;
	const uint32_t grid[3] = {nx, ny, nz};
	const uint32_t nxT = (uint32_t)wf.slc_bx.size() - 1u;
	const uint32_t nyT = (uint32_t)wf.slc_by.size() - 1u;
	uint32_t minW = UINT32_MAX;
	if (nxT > 1)
		for (uint32_t i = 0; i < nxT; ++i) minW = std::min(minW, wf.slc_bx[i+1] - wf.slc_bx[i]);
	if (nyT > 1)
		for (uint32_t i = 0; i < nyT; ++i) minW = std::min(minW, wf.slc_by[i+1] - wf.slc_by[i]);
	const unsigned int maxK = (nxT == 1 && nyT == 1) ? steps : std::max(2u, std::min(minW - 1u, 20u));

	id<MTLComputePipelineState> psoExc = (wf.slc_exc_v_buf || wf.slc_exc_i_buf) ? Pipeline("wf_slc_exc") : nil;
	id<MTLComputePipelineState> psoPrb = wf.slc_prb_buf ? Pipeline("wf_slc_prb") : nil;

	struct WF_SlcPointParams { uint32_t nx, ny, nz, ts, x0, x1, y0, y1, count, compBase; };

	@autoreleasepool
	{
		const bool useConc = (nxT > 1 && nyT > 1);
		id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:(useConc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial)];
		if (!enc)
			throw std::runtime_error("GPU_Backend_Metal: compute encoder allocation failed");
		ctx->UseResources(enc);

		// The arguments of the two updates and of the point kernels have binding points of their own
		// (METAL_CURRENTS_ARGS, METAL_POINT_ARGS): bound once, a dispatch only sets its pipeline and box.
		[enc setBytes:grid length:sizeof(grid) atIndex:3];
		for (int f = 0; f < 2; ++f)
			BindUpml(enc, f);

		// The nodes of tile (ix, iy) updated at step t of a pass: the tiles drift down one line per half step
		auto tileBox = [&](uint32_t ix, uint32_t iy, unsigned int t, bool currents) {
			const uint32_t shift = t + (currents ? 1u : 0u);
			CM_Box b;
			b.x0 = (wf.slc_bx[ix] > 0)    ? (wf.slc_bx[ix] - shift)   : 0u;
			b.x1 = (wf.slc_bx[ix+1] < nx) ? (wf.slc_bx[ix+1] - shift) : (currents ? nx - 1u : nx);
			b.y0 = (wf.slc_by[iy] > 0)    ? (wf.slc_by[iy] - shift)   : 0u;
			b.y1 = (wf.slc_by[iy+1] < ny) ? (wf.slc_by[iy+1] - shift) : (currents ? ny - 1u : ny);
			b.z0 = 0u;
			b.z1 = currents ? nz - 1u : nz;
			return b;
		};
		auto hit = [](const auto& points, const CM_Box& b) {
			for (const auto& p : points)
				if (p.x >= b.x0 && p.x < b.x1 && p.y >= b.y0 && p.y < b.y1)
					return true;
			return false;
		};

		for (unsigned int done = 0; done < steps; )
		{
			const unsigned int k = std::min(steps - done, maxK);
			for (uint32_t diag = 0; diag < nxT + nyT - 1u; ++diag)
			{
				const uint32_t ixMin = (diag >= nyT) ? (diag - nyT + 1u) : 0u;
				const uint32_t ixMax = std::min(diag, nxT - 1u);
				for (unsigned int half = 0; half < 2u*k; ++half)
				{
					const unsigned int t = half/2u;
					const bool currents = half & 1u;
					[enc setComputePipelineState:update_upml[currents]];
					for (uint32_t ix = ixMin; ix <= ixMax; ++ix)
					{
						const CM_Box b = tileBox(ix, diag - ix, t, currents);
						if (b.x1 <= b.x0 || b.y1 <= b.y0)
							continue;
						[enc setBytes:&b length:sizeof(b) atIndex:4];
						DispatchUpml(enc, b);
					}
					if (useConc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

					// the point operations of the tiles that hold any: the excitations, then the steady-state records
					auto points = [&](const auto& list, id<MTLBuffer> buffer, id<MTLComputePipelineState> pso, uint32_t compBase, bool perPoint) {
						bool any = false;
						for (uint32_t ix = ixMin; ix <= ixMax && !list.empty(); ++ix)
						{
							CM_Box b = tileBox(ix, diag - ix, t, currents);
							if (currents)
							{
								// the hooks see the last lines, which have no current update
								if (b.x1 + 1u == nx) b.x1 = nx;
								if (b.y1 + 1u == ny) b.y1 = ny;
							}
							if (!hit(list, b))
								continue;
							if (!any)
							{
								[enc setComputePipelineState:pso];
								[enc setBuffer:(currents ? curr : volt) offset:0 atIndex:METAL_POINT_ARGS];
								[enc setBuffer:buffer offset:0 atIndex:METAL_POINT_ARGS+1];
								any = true;
							}
							const WF_SlcPointParams pp = {nx, ny, nz, ts + done + t, b.x0, b.x1, b.y0, b.y1, (uint32_t)list.size(), compBase};
							[enc setBytes:&pp length:sizeof(pp) atIndex:METAL_POINT_ARGS+2];
							[enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(perPoint ? list.size() : 1, 1, 1)];
						}
						return any;
					};
					if (points(currents ? wf.slc_exc_i : wf.slc_exc_v, currents ? wf.slc_exc_i_buf : wf.slc_exc_v_buf, psoExc, currents ? 3u : 0u, false) && useConc)
						[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
					if (!currents)
						points(wf.slc_prb, wf.slc_prb_buf, psoPrb, 0u, true);   // reads the voltages, as the current update
				}
			}
			done += k;
		}
		[enc endEncoding];
	}
}

void GPU_Backend_Metal::Impl::BindUpml(id<MTLComputeCommandEncoder> enc, int f)
{
	const NSUInteger a = f ? METAL_CURRENTS_ARGS : 0;
	const uint64_t ns = cm_field[f].numSlots;
	[enc setBuffer:(f ? curr : volt) offset:0 atIndex:a+0];
	[enc setBuffer:(f ? volt : curr) offset:0 atIndex:a+1];
	[enc setBuffer:cm_index[f] offset:0 atIndex:a+2];
	[enc setBuffer:cm_upml_combos[f] offset:0 atIndex:a+5];
	if (cm_upml_prof[f])
		[enc setBuffer:cm_upml_prof[f] offset:0 atIndex:a+6];
	[enc setBuffer:(has_line_slot[f] ? cm_line_slot[f] : cm_slot[f]) offset:0 atIndex:a+7];
	[enc setBuffer:cm_state[f] offset:0 atIndex:a+8];
	if (cm_gxy[f])
		[enc setBuffer:cm_gxy[f] offset:0 atIndex:a+9];
	if (cm_gz[f])
		[enc setBuffer:cm_gz[f] offset:0 atIndex:a+10];
	[enc setBytes:&ns length:sizeof(ns) atIndex:a+11];
	if (has_line_slot[f])
		[enc setBytes:&line_slot_split[f] length:sizeof(uint32_t) atIndex:a+12];
}

void GPU_Backend_Metal::Impl::DispatchUpml(id<MTLComputeCommandEncoder> enc, const CM_Box& b)
{
	const size_t ni = b.z1 - b.z0, nj = b.y1 - b.y0, nk = ((b.x1 - b.x0) + 7u) / 8u;
	// Two SIMD groups per row cover the columns of most boards in one threadgroup, if the pipelines take that many threads
	bool wide = ni > 32u;
	for (id<MTLComputePipelineState> pso : {update_upml[0], update_upml[1]})
		wide = wide && (!pso || pso.maxTotalThreadsPerThreadgroup >= 512u);
	const NSUInteger w = (ni <= 16u) ? 16u : (wide ? 64u : 32u);
	// Give short slabs more independent groups and let Metal trim the final rows and columns.
	const NSUInteger h = std::min<NSUInteger>(4u, nj);
	[enc dispatchThreads:MTLSizeMake(ni, nj, nk)
	    threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
}

id<MTLCommandBuffer> GPU_Backend_Metal::Impl::TakeAhead(unsigned int ts, unsigned int steps)
{
	if (!wf.ahead)
		return nil;
	const bool fits = (wf.ahead_ts==ts) && (wf.ahead_steps==steps);
	id<MTLCommandBuffer> cmd = fits ? wf.ahead : nil;
	wf.ahead = nil;   // never committed if it does not fit
	wf.misses = fits ? 0 : wf.misses+1;
	return cmd;
}

void GPU_Backend_Metal::Impl::EncodeAhead()
{
	// The host stops the device at the next sample of a probe, dump or end criterion, each of them periodic.
	// Two periods, the longest batch and the first stop off its grid, predict nearly all batches. A wrong
	// guess costs the encoding only: the batch is used just for the timesteps it was encoded for.
	const unsigned int length = wf.batch;
	if (!length)
		return;   // no timing sample, possibly before the first period is known
	wf.batch = 0;
	if (length > wf.period[0])
	{
		wf.period[0] = length;
		wf.period[1] = 0;
	}
	else if (!wf.period[1] && (wf.now % wf.period[0]))
		wf.period[1] = wf.now;
	if (!wf.period[0] || wf.misses>=8)
		return;
	unsigned int steps = wf.period[0] - wf.now % wf.period[0];
	if (wf.period[1])
		steps = std::min(steps, wf.period[1] - wf.now % wf.period[1]);
	if (steps < 4)   // Engine_GPU runs these as single timesteps
		return;
	id<MTLCommandBuffer> next = ctx->NewCommandBuffer();
	EncodeSlabs(next, wf.now, steps);
	wf.ahead = next;
	wf.ahead_ts = wf.now;
	wf.ahead_steps = steps;
}

void GPU_Backend_Metal::RunWavefront(unsigned int ts, unsigned int steps)
{
	const Impl::Wavefront& wf = d->wf;
	if (!wf.active || steps < 4)
		throw std::logic_error("GPU_Backend_Metal::RunWavefront: invalid wavefront call");

	// Fast path 1: Concurrent Anti-Diagonal SLC-Parallelogram UPML Engine
	if (wf.slc_upml)
	{
		Metal_Context& c = *d->ctx;
		id<MTLCommandBuffer> ready = d->TakeAhead(ts, steps);
		if (ready)
		{
			// what is encoded so far runs first, then the batch encoded in advance
			c.Commit();
			c.cmd = ready;
		}
		else
		{
			if (c.enc)
			{
				[c.enc endEncoding];
				c.enc = nil;
			}
			if (!c.cmd)
				c.cmd = c.NewCommandBuffer();
			d->EncodeSlabs(c.cmd, ts, steps);
		}
		d->wf.now = ts + steps;
		d->wf.batch += steps;
		return;
	}

	// Fast path 2: Pure Stateless 2.5D Wavefront (K=2..4)
	const unsigned int kmax = wf.kmax;
	const unsigned int M = 2 * ((steps + 2 * kmax - 1) / (2 * kmax));
	if (2u * M > steps)
		throw std::logic_error("GPU_Backend_Metal::RunWavefront: cannot decompose steps into even wavefront passes");
	std::vector<unsigned int> plan(M, 2u);
	unsigned int rem = steps - 2u * M;
	for (unsigned int i = 0; i < M && rem > 0; ++i)
	{
		const unsigned int add = std::min(kmax - 2u, rem);
		plan[i] += add;
		rem -= add;
	}

	id<MTLComputePipelineState> psoUni[5]   = {nil, nil, wf.num_uniform ? d->Pipeline("wf_uniform_k2") : nil, (wf.num_uniform && kmax>=3) ? d->Pipeline("wf_uniform_k3") : nil, (wf.num_uniform && kmax>=4) ? d->Pipeline("wf_uniform_k4") : nil};
	id<MTLComputePipelineState> psoBr[5]    = {nil, nil, wf.num_branchless ? d->Pipeline("wf_branchless_k2") : nil, (wf.num_branchless && kmax>=3) ? d->Pipeline("wf_branchless_k3") : nil, (wf.num_branchless && kmax>=4) ? d->Pipeline("wf_branchless_k4") : nil};
	id<MTLComputePipelineState> psoBrExc[5] = {nil, nil, wf.num_branchless_exc ? d->Pipeline("wf_branchless_exc_k2") : nil, (wf.num_branchless_exc && kmax>=3) ? d->Pipeline("wf_branchless_exc_k3") : nil, (wf.num_branchless_exc && kmax>=4) ? d->Pipeline("wf_branchless_exc_k4") : nil};

	@autoreleasepool
	{
		if (d->ctx->enc)
		{
			[d->ctx->enc endEncoding];
			d->ctx->enc = nil;
		}
		if (!d->ctx->cmd)
		{
			d->ctx->cmd = [d->ctx->queue commandBuffer];
			if (!d->ctx->cmd)
				throw std::runtime_error("GPU_Backend_Metal: command buffer allocation failed");
		}
		id<MTLComputeCommandEncoder> enc = [d->ctx->cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
		if (!enc)
			throw std::runtime_error("GPU_Backend_Metal: concurrent compute encoder allocation failed");
		if (!d->ctx->resources.empty())
		{
			std::vector<__unsafe_unretained id<MTLResource>> list(d->ctx->resources.begin(), d->ctx->resources.end());
			[enc useResources:list.data() count:list.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
		}

		id<MTLBuffer> va = d->volt, ia = d->curr, vb = wf.volt2, ib = wf.curr2;

		unsigned int off = 0;
		for (size_t pi = 0; pi < plan.size(); ++pi)
		{
			const unsigned int k = plan[pi];
			const WF_Params P = {d->dim.nx, d->dim.ny, d->dim.nz, ts + off, wf.num_exc, wf.num_probes, 0, 0};
			if (wf.num_uniform)
			{
				[enc setComputePipelineState:psoUni[k]];
				[enc setBuffer:va offset:0 atIndex:0];
				[enc setBuffer:ia offset:0 atIndex:1];
				[enc setBuffer:vb offset:0 atIndex:2];
				[enc setBuffer:ib offset:0 atIndex:3];
				[enc setBytes:&P length:sizeof(P) atIndex:4];
				[enc setBuffer:wf.uniform_tiles offset:0 atIndex:5];
				[enc setBuffer:wf.g_axes_uniform offset:0 atIndex:6];
				[enc setBuffer:wf.excites_buf offset:0 atIndex:7];
				[enc setBuffer:wf.probes_buf offset:0 atIndex:8];
				[enc dispatchThreadgroups:MTLSizeMake(wf.num_uniform, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
			}
			if (wf.num_branchless)
			{
				[enc setComputePipelineState:psoBr[k]];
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
				[enc setComputePipelineState:psoBrExc[k]];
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
			if (pi + 1 < plan.size())
				[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
			off += k;
			std::swap(va, vb);
			std::swap(ia, ib);
		}
		[enc endEncoding];
	}
}
