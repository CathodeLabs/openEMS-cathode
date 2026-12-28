/*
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

// The part of the HIP runtime API the backend uses, as the CUDA calls of the same meaning:
// OPENEMS_HIP_AS_CUDA builds with the CUDA toolkit alone. A new HIP call needs its line here.

#ifndef HIP_CUDA_H
#define HIP_CUDA_H

#include <cuda_runtime.h>

#define hipDeviceProp_t            cudaDeviceProp
#define hipError_t                 cudaError_t
#define hipEvent_t                 cudaEvent_t
#define hipFuncAttributes          cudaFuncAttributes
#define hipStream_t                cudaStream_t

#define hipErrorOutOfMemory        cudaErrorMemoryAllocation
#define hipEventDisableTiming      cudaEventDisableTiming
#define hipHostRegisterDefault     cudaHostRegisterDefault
#define hipMemcpyDeviceToHost      cudaMemcpyDeviceToHost
#define hipMemcpyHostToDevice      cudaMemcpyHostToDevice
#define hipStreamNonBlocking       cudaStreamNonBlocking
#define hipSuccess                 cudaSuccess

#define hipEventCreate             cudaEventCreate
#define hipEventCreateWithFlags    cudaEventCreateWithFlags
#define hipEventDestroy            cudaEventDestroy
#define hipEventElapsedTime        cudaEventElapsedTime
#define hipEventRecord             cudaEventRecord
#define hipEventSynchronize        cudaEventSynchronize
#define hipFree                    cudaFree
#define hipFuncGetAttributes       cudaFuncGetAttributes
#define hipGetDeviceCount          cudaGetDeviceCount
#define hipGetDeviceProperties     cudaGetDeviceProperties
#define hipGetErrorString          cudaGetErrorString
#define hipGetLastError            cudaGetLastError
#define hipHostFree                cudaFreeHost
#define hipHostMalloc              cudaMallocHost
#define hipHostRegister            cudaHostRegister
#define hipHostUnregister          cudaHostUnregister
#define hipMalloc                  cudaMalloc
#define hipMemGetInfo              cudaMemGetInfo
#define hipMemcpy                  cudaMemcpy
#define hipMemcpyAsync             cudaMemcpyAsync
#define hipMemsetAsync             cudaMemsetAsync
#define hipSetDevice               cudaSetDevice
#define hipStreamCreateWithFlags   cudaStreamCreateWithFlags
#define hipStreamDestroy           cudaStreamDestroy
#define hipStreamSynchronize       cudaStreamSynchronize
#define hipStreamWaitEvent         cudaStreamWaitEvent

#endif // HIP_CUDA_H
