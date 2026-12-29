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

#ifndef ENGINE_CPU_KERNEL_H
#define ENGINE_CPU_KERNEL_H

// The data and the update kernels of Engine_CPU. The kernels are compiled
// once per instruction set (engine_cpu_kernels*.cpp) and chosen at run time,
// so this header holds plain data only: an inline function here, compiled
// with AVX2 in one file and without in another, could be merged by the linker
// into the AVX2 version for all callers.

#include <cstddef>
#include <cstdint>

#include "cell_model_data.h"

//! What the kernels of one engine read and write, filled by Engine_CPU::Init()
struct Engine_CPU_Kernel
{
	int F, S, M;                 //!< the fast, the split and the other slow axis
	unsigned int numLines[3];
	float* field[2];             //!< the voltages and the currents (ArrayNIJK data)
	size_t sN;                   //!< the stride of a component
	size_t s[3];                 //!< the stride of each mesh axis
	struct Component
	{
		const CellModel_Run* runs;
		const uint64_t* first;   //!< per line of the fast axis its first run, see CellModel_Component
		const CellModel_Set* sets;
		const CellModel_Pole* poles;   //!< the poles of the DISP sets
		const float* profile[5];  //!< UPML_PROFILE: per cell m, vv, uvv, ufo, ufn of the UPML along the fast axis
		float* state;            //!< per UPML run the flux of its cells; per DISP run per Drude/Lorentz pole J and, for a Lorentz pole, L, then per Debye pole W
		const float* gf;         //!< the geometry factor along the fast axis
		const double* gS;        //!< the geometry factors along the slow axes
		const double* gM;
		bool gfUniform;          //!< true when gf[k] == gfConst for all k along F
		float gfConst;
	} comp[2][3];                //!< [voltages, currents][component]
	//! Compact per-line fused 3-component segment along fast axis F (cyclic components c0=(F+1)%3, c1=(F+2)%3, c2=F)
	struct FastSeg
	{
		enum Class : uint8_t {NONE = 0, LOSSLESS = 1, LOSSY = 2, UPML = 3, UPML_PROFILE = 4, FALLBACK = 5, MIXED = 6, UPML4 = 7};
		uint32_t k0, k1;         //!< fast-axis range [k0, k1)
		uint32_t aux;            //!< index into fastUpml[f] (UPML) or fastProf[f] (UPML_PROFILE)
		uint8_t cls;             //!< FastSeg::Class
		uint8_t mask;            //!< UPML: 3-bit UPML mask; MIXED: 2 bits/comp (0=inert, 1=zero, 2=lossless, 3=lossy)
		uint16_t pad;
		float a[3];              //!< pre-multiplied (float)(set.m * slow) * (gfUniformAll ? gfConst : 1.0f) for c0,c1,c2
		float vv[3];             //!< vv for c0,c1,c2 (1.0f for LOSSLESS)
	};
	//! Auxiliary UPML data for FastSeg::UPML (ordered by c0,c1,c2)
	struct FastUpml
	{
		float uvv[3];
		float ufo[3];
		float ufn[3];
		int64_t stateOff[3];     //!< (int64_t)run.u - (int64_t)run.start into comp[f][c_i].state
	};
	//! Auxiliary profile data for FastSeg::UPML_PROFILE (ordered by c0,c1,c2)
	struct FastProf
	{
		float slow[3];           //!< (float)(gS[s] * gM[m]) for c0,c1,c2
		int64_t profOff[3];      //!< (int64_t)set.offset - (int64_t)run.start into comp[f][c_i].profile[q]
		int64_t stateOff[3];     //!< (int64_t)run.u - (int64_t)run.start into comp[f][c_i].state
		bool constant[3];        //!< true for a constant component mixed with a UPML profile
		uint8_t pad;
	};
	//! Four adjacent single-cell UPML runs, transposed for a contiguous SIMD load.
	struct Upml4
	{
		float vv[3][4], ag[3][4], uvv[3][4], ufo[3][4], ufn[3][4];
		uint64_t state[3];   //!< first state index in the group
	};
	const Upml4* upml4[2];
	const FastSeg* fastSegs[2];   //!< [voltages, currents] packed fused segments
	const uint64_t* fastFirst[2]; //!< [voltages, currents] first segment index per line (size nS*nM + 1)
	const FastUpml* fastUpml[2];  //!< [voltages, currents] UPML aux data
	const FastProf* fastProf[2];  //!< [voltages, currents] UPML_PROFILE aux data
	bool gfUniformAll[2];         //!< true if gfUniform for all 3 components of field f
};

//! A voltage or current update of the box [start, stop) (mesh lines)
typedef void (*Engine_CPU_Update)(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3]);
//! A pipelined voltage + current update of boxes [startV, stopV) and [startI, stopI)
typedef void (*Engine_CPU_UpdateVI)(const Engine_CPU_Kernel& k,
                                    const unsigned int startV[3], const unsigned int stopV[3],
                                    const unsigned int startI[3], const unsigned int stopI[3]);

namespace Engine_CPU_Generic
{
	void UpdateVoltages(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3]);
	void UpdateCurrents(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3]);
	void UpdateVoltagesAndCurrents(const Engine_CPU_Kernel& k,
	                               const unsigned int startV[3], const unsigned int stopV[3],
	                               const unsigned int startI[3], const unsigned int stopI[3]);
}

#ifdef OPENEMS_CPU_AVX2
namespace Engine_CPU_AVX2
{
	void UpdateVoltages(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3]);
	void UpdateCurrents(const Engine_CPU_Kernel& k, const unsigned int start[3], const unsigned int stop[3]);
	void UpdateVoltagesAndCurrents(const Engine_CPU_Kernel& k,
	                               const unsigned int startV[3], const unsigned int stopV[3],
	                               const unsigned int startI[3], const unsigned int stopI[3]);
}
#endif

#endif // ENGINE_CPU_KERNEL_H
