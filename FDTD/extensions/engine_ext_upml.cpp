/*
*	Copyright (C) 2010 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include "engine_ext_upml.h"
#include <type_traits>
#include "operator_ext_upml.h"
#include "FDTD/engine.h"
#include "FDTD/engine_sse.h"
#include "tools/useful.h"

Engine_Ext_UPML::Engine_Ext_UPML(Operator_Ext_UPML* op_ext) : Engine_Extension(op_ext)
{
	m_Op_UPML = op_ext;

	//this ABC extension should be executed first!
	m_Priority = ENG_EXT_PRIO_UPML;

	volt_flux.Init("volt_flux", m_Op_UPML->m_numLines);
	curr_flux.Init("curr_flux", m_Op_UPML->m_numLines);

	SetNumberOfThreads(1);
}

Engine_Ext_UPML::~Engine_Ext_UPML()
{
}

void Engine_Ext_UPML::SetNumberOfThreads(int nrThread)
{
	Engine_Extension::SetNumberOfThreads(nrThread);

	m_numX = AssignJobs2Threads(m_Op_UPML->m_numLines[0],m_NrThreads,false);
	m_start.resize(m_NrThreads,0);
	m_start.at(0)=0;
	for (size_t n=1; n<m_numX.size(); ++n)
		m_start.at(n) = m_start.at(n-1) + m_numX.at(n-1);
}

template <typename EngType>
void Engine_Ext_UPML::DoPreVoltageUpdatesImpl(EngType* eng, int threadID)
{
	if (m_Eng==NULL)
		return;
	if (threadID>=m_NrThreads)
		return;

	const unsigned int x0 = m_start.at(threadID), nx = m_numX.at(threadID);
	const unsigned int ny = m_Op_UPML->m_numLines[1], nz = m_Op_UPML->m_numLines[2];
	const unsigned int sx = m_Op_UPML->m_StartPos[0], sy = m_Op_UPML->m_StartPos[1], sz = m_Op_UPML->m_StartPos[2];
	if (nx==0 || ny==0 || nz==0)
		return;

	if constexpr (std::is_same<EngType, Engine_sse>::value)
	{
		const unsigned int numVec = eng->GetNumberOfVectors();
		f4vector* const f4Base = eng->f4_volt_ptr->data();
		const size_t fsN = eng->f4_volt_ptr->stride(0), fsX = eng->f4_volt_ptr->stride(1), fsY = eng->f4_volt_ptr->stride(2), fsZ = eng->f4_volt_ptr->stride(3);
		const unsigned int zVec0 = sz % numVec, zLane0 = sz / numVec;
		for (unsigned int lineX=0; lineX<nx; ++lineX)
		{
			const unsigned int lx = lineX + x0, gx = lx + sx;
			for (unsigned int ly=0; ly<ny; ++ly)
			{
				const unsigned int gy = ly + sy;
				const size_t fOff = gx*fsX + gy*fsY;
				for (int n=0; n<3; ++n)
				{
					f4vector* __restrict f4Row = f4Base + n*fsN + fOff;
					const FDTD_FLOAT* __restrict vvRow = &m_Op_UPML->vv(n, lx, ly, 0);
					const FDTD_FLOAT* __restrict foRow = &m_Op_UPML->vvfo(n, lx, ly, 0);
					FDTD_FLOAT* __restrict flRow = &volt_flux(n, lx, ly, 0);
					unsigned int zv = zVec0, zl = zLane0;
					for (unsigned int lz=0; lz<nz; ++lz)
					{
						FDTD_FLOAT& cell = f4Row[zv*fsZ].f[zl];
						const FDTD_FLOAT fl = flRow[lz];
						const FDTD_FLOAT f_help = vvRow[lz] * cell - foRow[lz] * fl;
						cell = fl;
						flRow[lz] = f_help;
						if (++zv == numVec) { zv = 0; ++zl; }
					}
				}
			}
		}
		return;
	}
	else if (eng->GetVoltageArray() && eng->GetVoltageArray()->stride(3)==1 && volt_flux.stride(3)==1 && m_Op_UPML->vv.stride(3)==1)
	{
		FDTD_FLOAT* const vBase = eng->GetVoltageArray()->data();
		const size_t vsN = eng->GetVoltageArray()->stride(0), vsX = eng->GetVoltageArray()->stride(1), vsY = eng->GetVoltageArray()->stride(2);
		for (unsigned int lineX=0; lineX<nx; ++lineX)
		{
			const unsigned int lx = lineX + x0, gx = lx + sx;
			for (unsigned int ly=0; ly<ny; ++ly)
			{
				const unsigned int gy = ly + sy;
				const size_t vOff = gx*vsX + gy*vsY + sz;
				for (int n=0; n<3; ++n)
				{
					FDTD_FLOAT* __restrict vRow = vBase + n*vsN + vOff;
					const FDTD_FLOAT* __restrict vvRow = &m_Op_UPML->vv(n, lx, ly, 0);
					const FDTD_FLOAT* __restrict foRow = &m_Op_UPML->vvfo(n, lx, ly, 0);
					FDTD_FLOAT* __restrict flRow = &volt_flux(n, lx, ly, 0);
					for (unsigned int lz=0; lz<nz; ++lz)
					{
						const FDTD_FLOAT fl = flRow[lz];
						const FDTD_FLOAT f_help = vvRow[lz] * vRow[lz] - foRow[lz] * fl;
						vRow[lz] = fl;
						flRow[lz] = f_help;
					}
				}
			}
		}
		return;
	}

	unsigned int pos[3], loc_pos[3];
	for (unsigned int lineX=0; lineX<nx; ++lineX)
	{
		loc_pos[0]=lineX+x0; pos[0] = loc_pos[0] + sx;
		for (loc_pos[1]=0; loc_pos[1]<ny; ++loc_pos[1])
		{
			pos[1] = loc_pos[1] + sy;
			for (loc_pos[2]=0; loc_pos[2]<nz; ++loc_pos[2])
			{
				pos[2] = loc_pos[2] + sz;
				for (int n=0; n<3; ++n)
				{
					const FDTD_FLOAT f_help = m_Op_UPML->vv(n, loc_pos[0], loc_pos[1], loc_pos[2]) * eng->EngType::GetVolt(n,pos)
					                        - m_Op_UPML->vvfo(n, loc_pos[0], loc_pos[1], loc_pos[2]) * volt_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]);
					eng->EngType::SetVolt(n,pos, volt_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]));
					volt_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]) = f_help;
				}
			}
		}
	}
}

void Engine_Ext_UPML::DoPreVoltageUpdates(int threadID)
{
	ENG_DISPATCH_ARGS(DoPreVoltageUpdatesImpl, threadID);
}

template <typename EngType>
void Engine_Ext_UPML::DoPostVoltageUpdatesImpl(EngType* eng, int threadID)
{
	if (m_Eng==NULL)
		return;
	if (threadID>=m_NrThreads)
		return;

	const unsigned int x0 = m_start.at(threadID), nx = m_numX.at(threadID);
	const unsigned int ny = m_Op_UPML->m_numLines[1], nz = m_Op_UPML->m_numLines[2];
	const unsigned int sx = m_Op_UPML->m_StartPos[0], sy = m_Op_UPML->m_StartPos[1], sz = m_Op_UPML->m_StartPos[2];
	if (nx==0 || ny==0 || nz==0)
		return;

	if constexpr (std::is_same<EngType, Engine_sse>::value)
	{
		const unsigned int numVec = eng->GetNumberOfVectors();
		f4vector* const f4Base = eng->f4_volt_ptr->data();
		const size_t fsN = eng->f4_volt_ptr->stride(0), fsX = eng->f4_volt_ptr->stride(1), fsY = eng->f4_volt_ptr->stride(2), fsZ = eng->f4_volt_ptr->stride(3);
		const unsigned int zVec0 = sz % numVec, zLane0 = sz / numVec;
		for (unsigned int lineX=0; lineX<nx; ++lineX)
		{
			const unsigned int lx = lineX + x0, gx = lx + sx;
			for (unsigned int ly=0; ly<ny; ++ly)
			{
				const unsigned int gy = ly + sy;
				const size_t fOff = gx*fsX + gy*fsY;
				for (int n=0; n<3; ++n)
				{
					f4vector* __restrict f4Row = f4Base + n*fsN + fOff;
					const FDTD_FLOAT* __restrict fnRow = &m_Op_UPML->vvfn(n, lx, ly, 0);
					FDTD_FLOAT* __restrict flRow = &volt_flux(n, lx, ly, 0);
					unsigned int zv = zVec0, zl = zLane0;
					for (unsigned int lz=0; lz<nz; ++lz)
					{
						FDTD_FLOAT& cell = f4Row[zv*fsZ].f[zl];
						const FDTD_FLOAT f_help = flRow[lz];
						const FDTD_FLOAT newFl = cell;
						flRow[lz] = newFl;
						cell = f_help + fnRow[lz] * newFl;
						if (++zv == numVec) { zv = 0; ++zl; }
					}
				}
			}
		}
		return;
	}
	else if (eng->GetVoltageArray() && eng->GetVoltageArray()->stride(3)==1 && volt_flux.stride(3)==1 && m_Op_UPML->vvfn.stride(3)==1)
	{
		FDTD_FLOAT* const vBase = eng->GetVoltageArray()->data();
		const size_t vsN = eng->GetVoltageArray()->stride(0), vsX = eng->GetVoltageArray()->stride(1), vsY = eng->GetVoltageArray()->stride(2);
		for (unsigned int lineX=0; lineX<nx; ++lineX)
		{
			const unsigned int lx = lineX + x0, gx = lx + sx;
			for (unsigned int ly=0; ly<ny; ++ly)
			{
				const unsigned int gy = ly + sy;
				const size_t vOff = gx*vsX + gy*vsY + sz;
				for (int n=0; n<3; ++n)
				{
					FDTD_FLOAT* __restrict vRow = vBase + n*vsN + vOff;
					const FDTD_FLOAT* __restrict fnRow = &m_Op_UPML->vvfn(n, lx, ly, 0);
					FDTD_FLOAT* __restrict flRow = &volt_flux(n, lx, ly, 0);
					for (unsigned int lz=0; lz<nz; ++lz)
					{
						const FDTD_FLOAT f_help = flRow[lz];
						const FDTD_FLOAT newFl = vRow[lz];
						flRow[lz] = newFl;
						vRow[lz] = f_help + fnRow[lz] * newFl;
					}
				}
			}
		}
		return;
	}

	unsigned int pos[3], loc_pos[3];
	for (unsigned int lineX=0; lineX<nx; ++lineX)
	{
		loc_pos[0]=lineX+x0; pos[0] = loc_pos[0] + sx;
		for (loc_pos[1]=0; loc_pos[1]<ny; ++loc_pos[1])
		{
			pos[1] = loc_pos[1] + sy;
			for (loc_pos[2]=0; loc_pos[2]<nz; ++loc_pos[2])
			{
				pos[2] = loc_pos[2] + sz;
				for (int n=0; n<3; ++n)
				{
					const FDTD_FLOAT f_help = volt_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]);
					volt_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]) = eng->EngType::GetVolt(n,pos);
					eng->EngType::SetVolt(n,pos, f_help + m_Op_UPML->vvfn(n, loc_pos[0], loc_pos[1], loc_pos[2]) * volt_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]));
				}
			}
		}
	}
}

void Engine_Ext_UPML::DoPostVoltageUpdates(int threadID)
{
	ENG_DISPATCH_ARGS(DoPostVoltageUpdatesImpl, threadID);
}

template <typename EngType>
void Engine_Ext_UPML::DoPreCurrentUpdatesImpl(EngType* eng, int threadID)
{
	if (m_Eng==NULL)
		return;
	if (threadID>=m_NrThreads)
		return;

	const unsigned int x0 = m_start.at(threadID), nx = m_numX.at(threadID);
	const unsigned int ny = m_Op_UPML->m_numLines[1], nz = m_Op_UPML->m_numLines[2];
	const unsigned int sx = m_Op_UPML->m_StartPos[0], sy = m_Op_UPML->m_StartPos[1], sz = m_Op_UPML->m_StartPos[2];
	if (nx==0 || ny==0 || nz==0)
		return;

	if constexpr (std::is_same<EngType, Engine_sse>::value)
	{
		const unsigned int numVec = eng->GetNumberOfVectors();
		f4vector* const f4Base = eng->f4_curr_ptr->data();
		const size_t fsN = eng->f4_curr_ptr->stride(0), fsX = eng->f4_curr_ptr->stride(1), fsY = eng->f4_curr_ptr->stride(2), fsZ = eng->f4_curr_ptr->stride(3);
		const unsigned int zVec0 = sz % numVec, zLane0 = sz / numVec;
		for (unsigned int lineX=0; lineX<nx; ++lineX)
		{
			const unsigned int lx = lineX + x0, gx = lx + sx;
			for (unsigned int ly=0; ly<ny; ++ly)
			{
				const unsigned int gy = ly + sy;
				const size_t fOff = gx*fsX + gy*fsY;
				for (int n=0; n<3; ++n)
				{
					f4vector* __restrict f4Row = f4Base + n*fsN + fOff;
					const FDTD_FLOAT* __restrict iiRow = &m_Op_UPML->ii(n, lx, ly, 0);
					const FDTD_FLOAT* __restrict foRow = &m_Op_UPML->iifo(n, lx, ly, 0);
					FDTD_FLOAT* __restrict flRow = &curr_flux(n, lx, ly, 0);
					unsigned int zv = zVec0, zl = zLane0;
					for (unsigned int lz=0; lz<nz; ++lz)
					{
						FDTD_FLOAT& cell = f4Row[zv*fsZ].f[zl];
						const FDTD_FLOAT fl = flRow[lz];
						const FDTD_FLOAT f_help = iiRow[lz] * cell - foRow[lz] * fl;
						cell = fl;
						flRow[lz] = f_help;
						if (++zv == numVec) { zv = 0; ++zl; }
					}
				}
			}
		}
		return;
	}
	else if (eng->GetCurrentArray() && eng->GetCurrentArray()->stride(3)==1 && curr_flux.stride(3)==1 && m_Op_UPML->ii.stride(3)==1)
	{
		FDTD_FLOAT* const cBase = eng->GetCurrentArray()->data();
		const size_t csN = eng->GetCurrentArray()->stride(0), csX = eng->GetCurrentArray()->stride(1), csY = eng->GetCurrentArray()->stride(2);
		for (unsigned int lineX=0; lineX<nx; ++lineX)
		{
			const unsigned int lx = lineX + x0, gx = lx + sx;
			for (unsigned int ly=0; ly<ny; ++ly)
			{
				const unsigned int gy = ly + sy;
				const size_t cOff = gx*csX + gy*csY + sz;
				for (int n=0; n<3; ++n)
				{
					FDTD_FLOAT* __restrict cRow = cBase + n*csN + cOff;
					const FDTD_FLOAT* __restrict iiRow = &m_Op_UPML->ii(n, lx, ly, 0);
					const FDTD_FLOAT* __restrict foRow = &m_Op_UPML->iifo(n, lx, ly, 0);
					FDTD_FLOAT* __restrict flRow = &curr_flux(n, lx, ly, 0);
					for (unsigned int lz=0; lz<nz; ++lz)
					{
						const FDTD_FLOAT fl = flRow[lz];
						const FDTD_FLOAT f_help = iiRow[lz] * cRow[lz] - foRow[lz] * fl;
						cRow[lz] = fl;
						flRow[lz] = f_help;
					}
				}
			}
		}
		return;
	}

	unsigned int pos[3], loc_pos[3];
	for (unsigned int lineX=0; lineX<nx; ++lineX)
	{
		loc_pos[0]=lineX+x0; pos[0] = loc_pos[0] + sx;
		for (loc_pos[1]=0; loc_pos[1]<ny; ++loc_pos[1])
		{
			pos[1] = loc_pos[1] + sy;
			for (loc_pos[2]=0; loc_pos[2]<nz; ++loc_pos[2])
			{
				pos[2] = loc_pos[2] + sz;
				for (int n=0; n<3; ++n)
				{
					const FDTD_FLOAT f_help = m_Op_UPML->ii(n, loc_pos[0], loc_pos[1], loc_pos[2]) * eng->EngType::GetCurr(n,pos)
					                        - m_Op_UPML->iifo(n, loc_pos[0], loc_pos[1], loc_pos[2]) * curr_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]);
					eng->EngType::SetCurr(n,pos, curr_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]));
					curr_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]) = f_help;
				}
			}
		}
	}
}

void Engine_Ext_UPML::DoPreCurrentUpdates(int threadID)
{
	ENG_DISPATCH_ARGS(DoPreCurrentUpdatesImpl, threadID);
}

template <typename EngType>
void Engine_Ext_UPML::DoPostCurrentUpdatesImpl(EngType* eng, int threadID)
{
	if (m_Eng==NULL)
		return;
	if (threadID>=m_NrThreads)
		return;

	const unsigned int x0 = m_start.at(threadID), nx = m_numX.at(threadID);
	const unsigned int ny = m_Op_UPML->m_numLines[1], nz = m_Op_UPML->m_numLines[2];
	const unsigned int sx = m_Op_UPML->m_StartPos[0], sy = m_Op_UPML->m_StartPos[1], sz = m_Op_UPML->m_StartPos[2];
	if (nx==0 || ny==0 || nz==0)
		return;

	if constexpr (std::is_same<EngType, Engine_sse>::value)
	{
		const unsigned int numVec = eng->GetNumberOfVectors();
		f4vector* const f4Base = eng->f4_curr_ptr->data();
		const size_t fsN = eng->f4_curr_ptr->stride(0), fsX = eng->f4_curr_ptr->stride(1), fsY = eng->f4_curr_ptr->stride(2), fsZ = eng->f4_curr_ptr->stride(3);
		const unsigned int zVec0 = sz % numVec, zLane0 = sz / numVec;
		for (unsigned int lineX=0; lineX<nx; ++lineX)
		{
			const unsigned int lx = lineX + x0, gx = lx + sx;
			for (unsigned int ly=0; ly<ny; ++ly)
			{
				const unsigned int gy = ly + sy;
				const size_t fOff = gx*fsX + gy*fsY;
				for (int n=0; n<3; ++n)
				{
					f4vector* __restrict f4Row = f4Base + n*fsN + fOff;
					const FDTD_FLOAT* __restrict fnRow = &m_Op_UPML->iifn(n, lx, ly, 0);
					FDTD_FLOAT* __restrict flRow = &curr_flux(n, lx, ly, 0);
					unsigned int zv = zVec0, zl = zLane0;
					for (unsigned int lz=0; lz<nz; ++lz)
					{
						FDTD_FLOAT& cell = f4Row[zv*fsZ].f[zl];
						const FDTD_FLOAT f_help = flRow[lz];
						const FDTD_FLOAT newFl = cell;
						flRow[lz] = newFl;
						cell = f_help + fnRow[lz] * newFl;
						if (++zv == numVec) { zv = 0; ++zl; }
					}
				}
			}
		}
		return;
	}
	else if (eng->GetCurrentArray() && eng->GetCurrentArray()->stride(3)==1 && curr_flux.stride(3)==1 && m_Op_UPML->iifn.stride(3)==1)
	{
		FDTD_FLOAT* const cBase = eng->GetCurrentArray()->data();
		const size_t csN = eng->GetCurrentArray()->stride(0), csX = eng->GetCurrentArray()->stride(1), csY = eng->GetCurrentArray()->stride(2);
		for (unsigned int lineX=0; lineX<nx; ++lineX)
		{
			const unsigned int lx = lineX + x0, gx = lx + sx;
			for (unsigned int ly=0; ly<ny; ++ly)
			{
				const unsigned int gy = ly + sy;
				const size_t cOff = gx*csX + gy*csY + sz;
				for (int n=0; n<3; ++n)
				{
					FDTD_FLOAT* __restrict cRow = cBase + n*csN + cOff;
					const FDTD_FLOAT* __restrict fnRow = &m_Op_UPML->iifn(n, lx, ly, 0);
					FDTD_FLOAT* __restrict flRow = &curr_flux(n, lx, ly, 0);
					for (unsigned int lz=0; lz<nz; ++lz)
					{
						const FDTD_FLOAT f_help = flRow[lz];
						const FDTD_FLOAT newFl = cRow[lz];
						flRow[lz] = newFl;
						cRow[lz] = f_help + fnRow[lz] * newFl;
					}
				}
			}
		}
		return;
	}

	unsigned int pos[3], loc_pos[3];
	for (unsigned int lineX=0; lineX<nx; ++lineX)
	{
		loc_pos[0]=lineX+x0; pos[0] = loc_pos[0] + sx;
		for (loc_pos[1]=0; loc_pos[1]<ny; ++loc_pos[1])
		{
			pos[1] = loc_pos[1] + sy;
			for (loc_pos[2]=0; loc_pos[2]<nz; ++loc_pos[2])
			{
				pos[2] = loc_pos[2] + sz;
				for (int n=0; n<3; ++n)
				{
					const FDTD_FLOAT f_help = curr_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]);
					curr_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]) = eng->EngType::GetCurr(n,pos);
					eng->EngType::SetCurr(n,pos, f_help + m_Op_UPML->iifn(n, loc_pos[0], loc_pos[1], loc_pos[2]) * curr_flux(n, loc_pos[0], loc_pos[1], loc_pos[2]));
				}
			}
		}
	}
}

void Engine_Ext_UPML::DoPostCurrentUpdates(int threadID)
{
	ENG_DISPATCH_ARGS(DoPostCurrentUpdatesImpl, threadID);
}
