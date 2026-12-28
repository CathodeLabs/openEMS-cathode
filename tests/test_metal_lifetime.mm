// SPDX-License-Identifier: GPL-3.0-or-later
#include "FDTD/metal/metal_internal.h"
#include <iostream>
#include <memory>

// A Python caller may run many simulations before an autorelease pool drains.
int main()
{
	@autoreleasepool
	{
		std::unique_ptr<GPU_Backend_Metal> backend(GPU_Backend_Metal::New());
		if (!backend)
			return 77;
		backend->DeviceAlloc(4096);
		__weak id<MTLBuffer> buffer = backend->GetImpl()->ctx->resources.back();
		Engine_GatherRegion region;
		for (int n=0; n<3; ++n)
			for (int k=0; k<3; ++k)
				region.lines[n][k] = {0};
		backend->GetImpl()->numCells = 4;   // 24 words, enough for two regions with line lists
		if (backend->SetSnapshotGather({region, region}, {region}))
			return 1;
		if (!backend->SetSnapshotGather({region}, {region}))
			return 1;
		__weak id<MTLBuffer> snap = backend->GetImpl()->snap;
		__weak id<MTLBuffer> lines = backend->GetImpl()->snap_lines;
		if (!snap || !lines)
			return 1;
		backend.reset();
		if (buffer || snap || lines)
		{
			std::cerr << "Metal buffer held past backend destruction" << std::endl;
			return 1;
		}
	}
	return 0;
}
