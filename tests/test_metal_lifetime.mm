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
		backend.reset();
		if (buffer)
		{
			std::cerr << "Metal buffer held past backend destruction" << std::endl;
			return 1;
		}
	}
	return 0;
}
