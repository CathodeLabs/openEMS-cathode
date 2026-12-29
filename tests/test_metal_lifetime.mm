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
		// A synchronization with no timesteps must not teach the predictor a new stop.
		auto& wf = backend->GetImpl()->wf;
		wf.period[0] = 8;
		wf.now = 11;
		wf.misses = 8;
		backend->GetImpl()->EncodeAhead();
		if (wf.period[1] || wf.ahead)
		{
			std::cerr << "Empty batch changed the Metal prediction" << std::endl;
			return 1;
		}
		wf.period[0] = 0;
		backend->GetImpl()->EncodeAhead();
		backend->DeviceAlloc(4096);
		__weak id<MTLBuffer> buffer = backend->GetImpl()->ctx->resources.back();
		Engine_GatherRegion region;
		for (int n=0; n<3; ++n)
			for (int k=0; k<3; ++k)
				region.lines[n][k] = {0};
		backend->GetImpl()->numCells = 1;   // a full pair of E and H dumps must still fit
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
