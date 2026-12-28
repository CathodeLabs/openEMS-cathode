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

id<MTLComputeCommandEncoder> Metal_Context::Encoder()
{
	if (enc)
		return enc;
	// command buffer and encoder are autoreleased: without a pool they would pile up for a run
	@autoreleasepool
	{
		if (!cmd)
		{
			cmd = [queue commandBuffer];
			if (!cmd)
				throw std::runtime_error("GPU_Backend_Metal: command buffer allocation failed");
		}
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
		const size_t stateBytes = src.numSlots*src.slotFloats*sizeof(float);
		F.state = (float*)d->NewResource(stateBytes);   // zero
		d->cm_state[f] = d->ctx->resources.back();
		d->cm_state_bytes[f] = stateBytes;
		d->cm_slot_floats[f] = src.slotFloats;
		total += stateBytes;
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

	// Compact 24-byte branchless combo tables + 1D mesh factors + O(1) 3D state & uniform prefix sums
	d->cm_g_axes = d->NewBuffer(d->wf_g_axes.size() * sizeof(float), d->wf_g_axes.data());
	const uint32_t spx = (d->dim.nx + 3u) / 4u, spy = (d->dim.ny + 3u) / 4u, spz = (d->dim.nz + 3u) / 4u;
	d->sp_nx = spx; d->sp_ny = spy; d->sp_nz = spz;
	for (int f=0; f<2; ++f)
	{
		const std::vector<CM_Combo>& cbs = m.field[f].combos;
		d->field_stateless[f] = (m.field[f].numSlots == 0);
		std::vector<float> fast(std::max<size_t>(cbs.size(), 1) * 6, 0.0f);
		std::vector<uint8_t> isSt(cbs.size(), 0);
		for (size_t i=0; i<cbs.size(); ++i)
		{
			float* dst = fast.data() + i * 6;
			if (cbs[i].state & CM_STATE)
				isSt[i] = 1;
			else
			{
				for (int n=0; n<3; ++n)
				{
					switch (cbs[i].cls[n])
					{
					case CM_LOSSLESS: dst[n] = 1.0f; dst[3+n] = cbs[i].m[n]; break;
					case CM_LOSSY:    dst[n] = cbs[i].vv[n]; dst[3+n] = cbs[i].m[n]; break;
					case CM_ZERO:     dst[n] = 0.0f; dst[3+n] = 0.0f; break;
					default:          dst[n] = 1.0f; dst[3+n] = 0.0f; break;
					}
				}
			}
		}
		d->cm_fast[f] = d->NewBuffer(fast.size() * sizeof(float), fast.data());
		if (index16 && d->dim.nx >= 8 && d->dim.ny >= 8 && d->dim.nz >= 8)
		{
			const uint16_t* idx = static_cast<const uint16_t*>(BufferContents(d->cm_index[f]));
			const uint32_t nx = d->dim.nx, ny = d->dim.ny, nz = d->dim.nz;
			const size_t mid = ((size_t)(nx/2) * ny + (ny/2)) * nz + (nz/2);
			const uint16_t refId = idx[mid];
			const bool hasUni = (cbs[refId].state & CM_LOSSLESS3) != 0;
			d->has_uni_ref[f] = hasUni;
			if (hasUni)
				for (int n=0; n<3; ++n) d->uni_m[f][n] = cbs[refId].m[n];

			// Detect outer Z-PML shell thickness along center (nx/2, ny/2) so interior tiles can split Z into
			// [0, zLo) (UPML) + [zLo, zHi) (pure uniform/fast X4!) + [zHi, nz) (UPML)!
			d->z_pml_lo[f] = 0; d->z_pml_hi[f] = nz;
			if (!d->field_stateless[f] && nz >= 40)
			{
				const size_t baseMid = ((size_t)(nx/2) * ny + (ny/2)) * nz;
				uint32_t zlo = 0;
				while (zlo < 24 && zlo < nz/4 && isSt[idx[baseMid + zlo]]) ++zlo;
				uint32_t zhi = nz;
				while (zhi > nz - 24 && zhi > (3*nz)/4 && isSt[idx[baseMid + zhi - 1]]) --zhi;
				// Round outward to 4-cell prefix-sum block boundaries
				zlo = (zlo + 3u) & ~3u;
				zhi = zhi & ~3u;
				if ((zlo > 0 || zhi < nz) && zhi > zlo + 32)
				{
					d->z_pml_lo[f] = zlo;
					d->z_pml_hi[f] = zhi;
				}
			}

			const size_t px = spx + 1, py = spy + 1, pz = spz + 1;
			std::vector<uint32_t> prefSt, prefNu;
			if (!d->field_stateless[f]) prefSt.assign(px * py * pz, 0);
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
				if (!prefSt.empty()) { build3D(prefSt); d->state_prefix[f].swap(prefSt); }
				if (!prefNu.empty()) { build3D(prefNu); d->nonuni_prefix[f].swap(prefNu); }
			}
		}
	}

	// Select both kernels once. The material index and the offset in the field are independent.
	const bool small = GPU_FieldIndex32(d->numCells);
	d->update[0] = d->Pipeline(small ? (index16 ? "cm_voltages16" : "cm_voltages32")
	                                 : (index16 ? "cm_voltages16_wide" : "cm_voltages32_wide"));
	d->update[1] = d->Pipeline(small ? (index16 ? "cm_currents16" : "cm_currents32")
	                                 : (index16 ? "cm_currents16_wide" : "cm_currents32_wide"));
	d->has_fast_x4 = small && index16;
	if (d->has_fast_x4)
	{
		d->update_fast[0] = d->Pipeline("cm_voltages16_fast_x4");
		d->update_fast[1] = d->Pipeline("cm_currents16_fast_x4");
		d->update_uni[0]  = d->Pipeline("cm_voltages16_uni_x4");
		d->update_uni[1]  = d->Pipeline("cm_currents16_uni_x4");
	}
	return true;
}

void GPU_Backend_Metal::Update(bool voltages, const Engine_Box& box)
{
	CM_Box b;
	if (!GPU_UpdateBox(box, d->dim.nx, d->dim.ny, d->dim.nz, b))
		return;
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
	const size_t gOff = f ? (size_t)3 * (d->dim.nx + d->dim.ny + d->dim.nz) * sizeof(float) : 0;

	auto dispatchSubBox = [&](const CM_Box& sb) {
		if (sb.x1 <= sb.x0 || sb.y1 <= sb.y0 || sb.z1 <= sb.z0) return;
		const bool canX4 = d->has_fast_x4 && (sb.x1 - sb.x0 >= 4u);
		const bool isUni = canX4 && d->has_uni_ref[f] && !d->nonuni_prefix[f].empty() && (queryPrefix(d->nonuni_prefix[f], sb) == 0u);
		if (isUni)
		{
			const float m3[4] = {d->uni_m[f][0], d->uni_m[f][1], d->uni_m[f][2], 0.0f};
			[enc setComputePipelineState:d->update_uni[f]];
			[enc setBuffer:(voltages ? d->volt : d->curr) offset:0 atIndex:0];
			[enc setBuffer:(voltages ? d->curr : d->volt) offset:0 atIndex:1];
			[enc setBytes:m3 length:sizeof(m3) atIndex:2];
			[enc setBytes:grid length:sizeof(grid) atIndex:3];
			[enc setBytes:&sb length:sizeof(CM_Box) atIndex:4];
			[enc setBuffer:d->cm_g_axes offset:gOff atIndex:5];
			const size_t ni = sb.z1 - sb.z0, nj = sb.y1 - sb.y0, nk = ((sb.x1 - sb.x0) + 3u) / 4u;
			const NSUInteger h = std::max<NSUInteger>(1, std::min<NSUInteger>(8, nj));
			[enc dispatchThreadgroups:MTLSizeMake((ni + 31u) / 32u, (nj + h - 1u) / h, nk)
			    threadsPerThreadgroup:MTLSizeMake(32, h, 1)];
			return;
		}
		const bool isFast = canX4 && (d->field_stateless[f] || (!d->state_prefix[f].empty() && queryPrefix(d->state_prefix[f], sb) == 0u));
		if (isFast)
		{
			[enc setComputePipelineState:d->update_fast[f]];
			[enc setBuffer:(voltages ? d->volt : d->curr) offset:0 atIndex:0];
			[enc setBuffer:(voltages ? d->curr : d->volt) offset:0 atIndex:1];
			[enc setBuffer:d->cm_index[f] offset:0 atIndex:2];
			[enc setBytes:grid length:sizeof(grid) atIndex:3];
			[enc setBytes:&sb length:sizeof(CM_Box) atIndex:4];
			[enc setBuffer:d->cm_fast[f] offset:0 atIndex:5];
			[enc setBuffer:d->cm_g_axes offset:gOff atIndex:6];
			const size_t ni = sb.z1 - sb.z0, nj = sb.y1 - sb.y0, nk = ((sb.x1 - sb.x0) + 3u) / 4u;
			const NSUInteger h = std::max<NSUInteger>(1, std::min<NSUInteger>(8, nj));
			[enc dispatchThreadgroups:MTLSizeMake((ni + 31u) / 32u, (nj + h - 1u) / h, nk)
			    threadsPerThreadgroup:MTLSizeMake(32, h, 1)];
			return;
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
	// On Apple Silicon, stateful models (UPML/DISP) run faster with X4-unrolled SLC temporal blocking
	// (zero register spilling), while stateless models run our single-dispatch K=3..4 wavefront!
	if (d->wf_has_state)
		return 0;
	const uint32_t nx = d->dim.nx, ny = d->dim.ny, nz = d->dim.nz;
	if (nx < 24 || ny < 24 || nz < 24)
		return 0;

	const std::vector<CM_Combo>& cV = d->wf_combos[0];
	const std::vector<CM_Combo>& cI = d->wf_combos[1];
	const bool anyDisp = false, anyUpml = false;
	(void)anyDisp; (void)anyUpml;

	// Check memory budget for secondary ping-pong field & state buffers
	const size_t fbytes = 3 * d->numCells * sizeof(float);
	const size_t sbytes = d->cm_state_bytes[0] + d->cm_state_bytes[1];
	const uint64_t maxWS = [d->device recommendedMaxWorkingSetSize];
	if (maxWS > 0 && (2 * fbytes + sbytes) > maxWS / 2)
		return 0;

	// Wave-optimal K_max selection for Apple Silicon (32-core wave quantization + register budget!):
	// - Dispersive: K_max = 2 (28x28 tiles, <= 30 pipeline floats -> zero spill!)
	// - UPML: K_max = 3 (26x26 tiles, 64 TGs = 2.00 exact waves on 200^3, zero spill!)
	// - Stateless: compare 32-core waves/step for K=3 (26x26) vs K=4 (24x24) -> picks K=3 on 200^3 (64 TGs!), K=4 on 311^3 (169 TGs!)
	unsigned int kmax = 4;
	if (anyDisp)
		kmax = 2;
	else if (anyUpml)
		kmax = 3;
	else
	{
		const uint32_t tgs3 = ((ny + 25) / 26) * ((nz + 25) / 26);
		const uint32_t tgs4 = ((ny + 23) / 24) * ((nz + 23) / 24);
		const double w3 = (double)((tgs3 + 31) / 32) / 3.0;
		const double w4 = (double)((tgs4 + 31) / 32) / 4.0;
		if (w3 <= w4 * 1.02)
			kmax = 3;
	}
	const uint32_t maxTileW = 32u - 2u * kmax; // 24 for K=4, 26 for K=3, 28 for K=2

	const uint16_t* idxV = static_cast<const uint16_t*>(BufferContents(d->cm_index[0]));
	const uint16_t* idxI = static_cast<const uint16_t*>(BufferContents(d->cm_index[1]));

	// Balanced tiling along Y and Z (width <= maxTileW, ZERO sliver tiles!)
	auto balancedBorders = [](uint32_t N, uint32_t maxW) {
		const uint32_t cnt = (N + maxW - 1) / maxW;
		std::vector<uint32_t> b;
		b.reserve(cnt + 1);
		for (uint32_t i = 0; i <= cnt; ++i)
			b.push_back((uint32_t)(((uint64_t)i * N) / cnt));
		return b;
	};

	// Detect X-PML shell thickness on interior YZ line (ny/2, nz/2) so interior YZ tiles split X at [0, pmlLo), [pmlLo, pmlHi), [pmlHi, nx)
	// and run the huge stateless interior [pmlLo, pmlHi) in pure zero-index wf_uniform!
	uint32_t xPmlLo = 0, xPmlHi = nx;
	if (anyUpml && nx >= 40)
	{
		const size_t yMid = ny / 2, zMid = nz / 2;
		auto hasStateX = [&](uint32_t x) {
			const size_t idx = ((size_t)x * ny + yMid) * nz + zMid;
			return (cV[idxV[idx]].state & CM_STATE) || (cI[idxI[idx]].state & CM_STATE);
		};
		uint32_t lo = 0;
		while (lo < 24 && lo < nx / 4 && hasStateX(lo)) ++lo;
		if (lo > 0) xPmlLo = std::min(nx / 3, lo + kmax);
		uint32_t hi = nx;
		while (hi > nx - 24 && hi > (3 * nx) / 4 && hasStateX(hi - 1)) --hi;
		if (hi < nx && hi > xPmlLo + 2 * kmax) xPmlHi = std::max(xPmlLo, hi - kmax);
	}

	const uint32_t xChunk = (!d->wf_has_state && nx <= 128) ? 32u : nx;
	const std::vector<uint32_t> by = balancedBorders(ny, maxTileW);
	const std::vector<uint32_t> bz = balancedBorders(nz, maxTileW);
	const uint32_t nby = (uint32_t)by.size() - 1;
	const uint32_t nbz = (uint32_t)bz.size() - 1;

	// Build g_axes_uniform with exact outer-face PEC/PMC zeroing baked into the 1D mesh factors!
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
			if (!d->wf_has_state)
			{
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

	// Precompute per-combo flags (0 = stateless, 1 = upml, 2 = disp)
	std::vector<uint8_t> cFlagV(cV.size(), 0), cFlagI(cI.size(), 0);
	for (size_t i=0; i<cV.size(); ++i)
		for (int c=0; c<3; ++c)
		{
			if (cV[i].cls[c] == CM_DISP) cFlagV[i] |= 2;
			else if (cV[i].cls[c] == CM_UPML || cV[i].cls[c] == CM_UPML_PROFILE) cFlagV[i] |= 1;
		}
	for (size_t i=0; i<cI.size(); ++i)
		for (int c=0; c<3; ++c)
			if (cI[i].cls[c] == CM_UPML || cI[i].cls[c] == CM_UPML_PROFILE) cFlagI[i] |= 1;

	std::vector<WF_Tile> uniformTiles, branchlessTiles, branchlessExcTiles, upmlTiles, dispTiles;
	auto classifyAndAdd = [&](uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1, uint32_t z0, uint32_t z1) {
		WF_Tile tile = {x0, x1, y0, y1, z0, z1, 0, 0, 0, 0, 0, 0, 0, 0};
		const uint32_t lx0 = (x0 >= kmax) ? x0 - kmax : 0, lx1 = std::min(nx, x1 + kmax);
		const uint32_t ly0 = (y0 >= kmax) ? y0 - kmax : 0, ly1 = std::min(ny, y1 + kmax);
		const uint32_t lz0 = (z0 >= kmax) ? z0 - kmax : 0, lz1 = std::min(nz, z1 + kmax);
		for (const GPU_WavefrontExcite& e : excites)
			if (e.x >= lx0 && e.x < lx1 && e.y >= ly0 && e.y < ly1 && e.z >= lz0 && e.z < lz1)
			{ tile.has_exc |= 1u; break; }
		for (const GPU_WavefrontProbe& p : probes)
			if (p.x >= x0 && p.x < x1 && p.y >= y0 && p.y < y1 && p.z >= z0 && p.z < z1)
			{ tile.has_exc |= 2u; break; }

		uint8_t stateMask = 0;
		bool isUniform = hasRefUniform;
		for (uint32_t x=lx0; x<lx1; ++x)
		{
			const bool xBnd = (x == 0 || x >= nx - 2);
			for (uint32_t y=ly0; y<ly1; ++y)
			{
				const bool xyBnd = xBnd || (y == 0 || y >= ny - 2);
				const size_t base = ((size_t)x * ny + y) * nz;
				for (uint32_t z=lz0; z<lz1; ++z)
				{
					const uint16_t iv = idxV[base + z], ii = idxI[base + z];
					stateMask |= cFlagV[iv] | cFlagI[ii];
					if (isUniform)
					{
						if (stateMask)
							isUniform = false;
						else if (!xyBnd && z > 0 && z < nz - 2)
						{
							if (iv != refIdV || ii != refIdI) isUniform = false;
						}
						else
						{
							if (!checkFaceExact(false, x, y, z, cV[iv])) isUniform = false;
							else if (x < nx - 1 && y < ny - 1 && z < nz - 1 && !checkFaceExact(true, x, y, z, cI[ii]))
								isUniform = false;
						}
					}
				}
			}
		}
		if (stateMask & 2)
			dispTiles.push_back(tile);
		else if (stateMask & 1)
			upmlTiles.push_back(tile);
		else if (isUniform)
		{
			tile.mv0 = refMV[0]; tile.mv1 = refMV[1]; tile.mv2 = refMV[2];
			tile.mi0 = refMI[0]; tile.mi1 = refMI[1]; tile.mi2 = refMI[2];
			uniformTiles.push_back(tile);
		}
		else if (tile.has_exc)
			branchlessExcTiles.push_back(tile);
		else
			branchlessTiles.push_back(tile);
	};

	const std::vector<uint32_t> bxPlain = balancedBorders(nx, xChunk);
	for (uint32_t iy=0; iy<nby; ++iy)
	{
		const uint32_t y0 = by[iy], y1 = by[iy+1];
		for (uint32_t iz=0; iz<nbz; ++iz)
		{
			const uint32_t z0 = bz[iz], z1 = bz[iz+1];
			// If UPML shell exists along X, check if the interior X-span [xPmlLo, xPmlHi) is stateless on this YZ tile;
			// if so, split X into [0, xPmlLo), [xPmlLo, xPmlHi), [xPmlHi, nx) so the interior runs pure wf_uniform!
			bool splitXForPml = false;
			if (anyUpml && (xPmlLo > 0 || xPmlHi < nx) && (xPmlHi > xPmlLo + 2 * kmax))
			{
				const uint32_t ly0 = (y0 >= kmax) ? y0 - kmax : 0, ly1 = std::min(ny, y1 + kmax);
				const uint32_t lz0 = (z0 >= kmax) ? z0 - kmax : 0, lz1 = std::min(nz, z1 + kmax);
				// Quick check at middle X slice: if y/z halo has no UPML/DISP, splitting X unlocks pure stateless interior!
				const uint32_t xm = (xPmlLo + xPmlHi) / 2;
				bool yzStateful = false;
				for (uint32_t y=ly0; y<ly1 && !yzStateful; ++y)
				{
					const size_t base = ((size_t)xm * ny + y) * nz;
					for (uint32_t z=lz0; z<lz1; ++z)
						if (cFlagV[idxV[base + z]] || cFlagI[idxI[base + z]]) { yzStateful = true; break; }
				}
				splitXForPml = !yzStateful;
			}
			if (splitXForPml)
			{
				if (xPmlLo > 0) classifyAndAdd(0, xPmlLo, y0, y1, z0, z1);
				classifyAndAdd(xPmlLo, xPmlHi, y0, y1, z0, z1);
				if (xPmlHi < nx) classifyAndAdd(xPmlHi, nx, y0, y1, z0, z1);
			}
			else
			{
				for (size_t ix=0; ix + 1 < bxPlain.size(); ++ix)
					classifyAndAdd(bxPlain[ix], bxPlain[ix+1], y0, y1, z0, z1);
			}
		}
	}

	// Allocate secondary ping-pong fields & state buffers (Private storage!)
	Impl::Wavefront& wf = d->wf;
	wf.volt2 = [d->device newBufferWithLength:fbytes options:MTLResourceStorageModePrivate];
	wf.curr2 = wf.volt2 ? [d->device newBufferWithLength:fbytes options:MTLResourceStorageModePrivate] : nil;
	if (!wf.curr2)
	{
		ReleaseWavefront();
		return 0;
	}
	if (d->cm_state_bytes[0] > 0)
	{
		wf.stateV2 = [d->device newBufferWithLength:d->cm_state_bytes[0] options:MTLResourceStorageModePrivate];
		if (!wf.stateV2) { ReleaseWavefront(); return 0; }
	}
	if (d->cm_state_bytes[1] > 0)
	{
		wf.stateI2 = [d->device newBufferWithLength:d->cm_state_bytes[1] options:MTLResourceStorageModePrivate];
		if (!wf.stateI2) { ReleaseWavefront(); return 0; }
	}
	wf.g_axes = d->NewBuffer(d->wf_g_axes.size() * sizeof(float), d->wf_g_axes.data());
	wf.g_axes_uniform = d->NewBuffer(gUniform.size() * sizeof(float), gUniform.data());
	std::vector<WF_BranchlessCombo> bV(cV.size()), bI(cI.size());
	for (size_t i=0; i<cV.size(); ++i) bV[i] = MakeBranchlessCombo(cV[i]);
	for (size_t i=0; i<cI.size(); ++i) bI[i] = MakeBranchlessCombo(cI[i]);
	wf.combosV = d->NewBuffer(bV.size() * sizeof(WF_BranchlessCombo), bV.data());
	wf.combosI = d->NewBuffer(bI.size() * sizeof(WF_BranchlessCombo), bI.data());
	wf.num_uniform = (uint32_t)uniformTiles.size();
	wf.num_branchless = (uint32_t)branchlessTiles.size();
	wf.num_branchless_exc = (uint32_t)branchlessExcTiles.size();
	wf.num_upml = (uint32_t)upmlTiles.size();
	wf.num_disp = (uint32_t)dispTiles.size();
	if (wf.num_uniform)
		wf.uniform_tiles = d->NewBuffer(uniformTiles.size() * sizeof(WF_Tile), uniformTiles.data());
	if (wf.num_branchless)
		wf.branchless_tiles = d->NewBuffer(branchlessTiles.size() * sizeof(WF_Tile), branchlessTiles.data());
	if (wf.num_branchless_exc)
		wf.branchless_exc_tiles = d->NewBuffer(branchlessExcTiles.size() * sizeof(WF_Tile), branchlessExcTiles.data());
	if (wf.num_upml)
		wf.upml_tiles = d->NewBuffer(upmlTiles.size() * sizeof(WF_Tile), upmlTiles.data());
	if (wf.num_disp)
		wf.disp_tiles = d->NewBuffer(dispTiles.size() * sizeof(WF_Tile), dispTiles.data());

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

	// Pre-warm only the needed wavefront pipelines once
	if (wf.num_uniform) { d->Pipeline("wf_uniform_k2"); if (kmax>=3) d->Pipeline("wf_uniform_k3"); if (kmax>=4) d->Pipeline("wf_uniform_k4"); }
	if (wf.num_branchless) { d->Pipeline("wf_branchless_k2"); if (kmax>=3) d->Pipeline("wf_branchless_k3"); if (kmax>=4) d->Pipeline("wf_branchless_k4"); }
	if (wf.num_branchless_exc) { d->Pipeline("wf_branchless_exc_k2"); if (kmax>=3) d->Pipeline("wf_branchless_exc_k3"); if (kmax>=4) d->Pipeline("wf_branchless_exc_k4"); }
	if (wf.num_upml) { d->Pipeline("wf_upml_k2"); if (kmax>=3) d->Pipeline("wf_upml_k3"); }
	if (wf.num_disp) { d->Pipeline("wf_disp_k2"); }

	wf.active = true;
	wf.index16 = true;
	wf.hasState = (wf.num_upml > 0 || wf.num_disp > 0);
	wf.kmax = kmax;
	if (g_settings.GetVerboseLevel()>0)
		std::cout << "GPU_Backend_Metal: wavefront K<=" << kmax << " (" << wf.num_uniform << " uniform, " << wf.num_branchless
		          << " branchless, " << wf.num_branchless_exc << " exc, " << wf.num_upml << " upml, " << wf.num_disp << " disp tiles)" << std::endl;
	return kmax;
}

void GPU_Backend_Metal::RunWavefront(unsigned int ts, unsigned int steps)
{
	const Impl::Wavefront& wf = d->wf;
	if (!wf.active || steps < 4)
		throw std::logic_error("GPU_Backend_Metal::RunWavefront: invalid wavefront call");

	// Decompose steps into an EVEN number of launches of K in [2, wf.kmax]:
	// even launch count guarantees final fields AND state buffers land directly in primary buffers with ZERO blits!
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
	id<MTLComputePipelineState> psoUpml[5]  = {nil, nil, wf.num_upml ? d->Pipeline("wf_upml_k2") : nil, (wf.num_upml && kmax>=3) ? d->Pipeline("wf_upml_k3") : nil, nil};
	id<MTLComputePipelineState> psoDisp     = wf.num_disp ? d->Pipeline("wf_disp_k2") : nil;

	// Use a concurrent compute encoder so all disjoint tiers run in parallel across all GPU cores,
	// with a single lightweight buffer memory barrier between time-step passes!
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
		id<MTLBuffer> sva = d->cm_state[0], sia = d->cm_state[1];
		id<MTLBuffer> svb = wf.stateV2 ? wf.stateV2 : d->cm_state[0];
		id<MTLBuffer> sib = wf.stateI2 ? wf.stateI2 : d->cm_state[1];
		const uint32_t sfV = d->cm_slot_floats[0];

		unsigned int off = 0;
		for (size_t pi = 0; pi < plan.size(); ++pi)
		{
			const unsigned int k = plan[pi];
			const WF_Params P = {d->dim.nx, d->dim.ny, d->dim.nz, ts + off, wf.num_exc, wf.num_probes};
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
			if (wf.num_upml)
			{
				[enc setComputePipelineState:psoUpml[k]];
				[enc setBuffer:va offset:0 atIndex:0];
				[enc setBuffer:ia offset:0 atIndex:1];
				[enc setBuffer:vb offset:0 atIndex:2];
				[enc setBuffer:ib offset:0 atIndex:3];
				[enc setBytes:&P length:sizeof(P) atIndex:4];
				[enc setBuffer:wf.upml_tiles offset:0 atIndex:5];
				[enc setBuffer:d->cm_index[0] offset:0 atIndex:6];
				[enc setBuffer:d->cm_index[1] offset:0 atIndex:7];
				[enc setBytes:&d->cm_field[0] length:sizeof(CM_Field) atIndex:8];
				[enc setBytes:&d->cm_field[1] length:sizeof(CM_Field) atIndex:9];
				[enc setBuffer:sva offset:0 atIndex:10];
				[enc setBuffer:sia offset:0 atIndex:11];
				[enc setBuffer:svb offset:0 atIndex:12];
				[enc setBuffer:sib offset:0 atIndex:13];
				[enc setBuffer:wf.excites_buf offset:0 atIndex:14];
				[enc setBuffer:wf.probes_buf offset:0 atIndex:15];
				[enc dispatchThreadgroups:MTLSizeMake(wf.num_upml, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
			}
			if (wf.num_disp)
			{
				[enc setComputePipelineState:psoDisp];
				[enc setBuffer:va offset:0 atIndex:0];
				[enc setBuffer:ia offset:0 atIndex:1];
				[enc setBuffer:vb offset:0 atIndex:2];
				[enc setBuffer:ib offset:0 atIndex:3];
				[enc setBytes:&P length:sizeof(P) atIndex:4];
				[enc setBuffer:wf.disp_tiles offset:0 atIndex:5];
				[enc setBuffer:d->cm_index[0] offset:0 atIndex:6];
				[enc setBuffer:d->cm_index[1] offset:0 atIndex:7];
				[enc setBytes:&d->cm_field[0] length:sizeof(CM_Field) atIndex:8];
				[enc setBytes:&d->cm_field[1] length:sizeof(CM_Field) atIndex:9];
				[enc setBuffer:sva offset:0 atIndex:10];
				[enc setBuffer:sia offset:0 atIndex:11];
				[enc setBuffer:svb offset:0 atIndex:12];
				[enc setBuffer:sib offset:0 atIndex:13];
				[enc setBuffer:wf.excites_buf offset:0 atIndex:14];
				[enc setBuffer:wf.probes_buf offset:0 atIndex:15];
				[enc setBytes:&sfV length:sizeof(sfV) atIndex:16];
				[enc dispatchThreadgroups:MTLSizeMake(wf.num_disp, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
			}
			if (pi + 1 < plan.size())
				[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
			off += k;
			std::swap(va, vb);
			std::swap(ia, ib);
			std::swap(sva, svb);
			std::swap(sia, sib);
		}
		[enc endEncoding];
	}
}
