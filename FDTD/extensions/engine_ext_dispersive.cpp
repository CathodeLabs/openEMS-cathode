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

#include "engine_ext_dispersive.h"
#include "operator_ext_dispersive.h"
#include "FDTD/engine_sse.h"

Engine_Ext_Dispersive::Engine_Ext_Dispersive(Operator_Ext_Dispersive* op_ext_disp) : Engine_Extension(op_ext_disp)
{
	m_Op_Ext_Disp = op_ext_disp;
	int order = m_Op_Ext_Disp->m_Order;
	curr_ADE = new FDTD_FLOAT**[order];
	volt_ADE = new FDTD_FLOAT**[order];
	for (int o=0;o<order;++o)
	{
		curr_ADE[o] = new FDTD_FLOAT*[3];
		volt_ADE[o] = new FDTD_FLOAT*[3];
		for (int n=0; n<3; ++n)
		{
			if (m_Op_Ext_Disp->m_curr_ADE_On[o]==true)
			{
				curr_ADE[o][n] = new FDTD_FLOAT[m_Op_Ext_Disp->m_LM_Count[o]];
				for (size_t i=0; i<m_Op_Ext_Disp->m_LM_Count[o]; ++i)
					curr_ADE[o][n][i]=0.0;
			}
			else
				curr_ADE[o][n] = NULL;
			if (m_Op_Ext_Disp->m_volt_ADE_On[o]==true)
			{
				volt_ADE[o][n] = new FDTD_FLOAT[m_Op_Ext_Disp->m_LM_Count[o]];
				for (size_t i=0; i<m_Op_Ext_Disp->m_LM_Count[o]; ++i)
					volt_ADE[o][n][i]=0.0;
			}
			else
				volt_ADE[o][n] = NULL;
		}
	}
	m_Index.resize(order);
	for (int o=0;o<order;++o)
		m_Index[o].SetList(m_Op_Ext_Disp->m_LM_Count[o], m_Op_Ext_Disp->m_LM_pos[o]);
}

Engine_Ext_Dispersive::~Engine_Ext_Dispersive()
{
	if (curr_ADE==NULL && volt_ADE==NULL)
		return;

	for (int o=0;o<m_Op_Ext_Disp->m_Order;++o)
	{
		for (int n=0; n<3; ++n)
		{
			delete[] curr_ADE[o][n];
			delete[] volt_ADE[o][n];
		}
		delete[] curr_ADE[o];
		delete[] volt_ADE[o];
	}
	delete[] curr_ADE;
	curr_ADE=NULL;

	delete[] volt_ADE;
	volt_ADE=NULL;
}

void Engine_Ext_Dispersive::SetEngine(Engine* eng)
{
	Engine_Extension::SetEngine(eng);
	m_VoltBase = nullptr;
	m_CurrBase = nullptr;
	m_VoltOff.clear();
	m_CurrOff.clear();
}

void Engine_Ext_Dispersive::SetNumberOfThreads(int nrThread)
{
	Engine_Extension::SetNumberOfThreads(nrThread);
	BuildFlatOffsets();
}

void Engine_Ext_Dispersive::BuildFlatOffsets()
{
	m_VoltBase = nullptr;
	m_CurrBase = nullptr;
	m_VoltCompStride = m_CurrCompStride = 0;
	m_VoltOff.clear();
	m_CurrOff.clear();
	if (!m_Eng)
		return;
	const int order = m_Op_Ext_Disp->m_Order;
	if (Engine_sse* sse = dynamic_cast<Engine_sse*>(m_Eng))
	{
		if (!sse->f4_volt_ptr || !sse->f4_curr_ptr)
			return;
		const unsigned int numVec = sse->GetNumberOfVectors();
		m_VoltBase = reinterpret_cast<FDTD_FLOAT*>(sse->f4_volt_ptr->data());
		m_CurrBase = reinterpret_cast<FDTD_FLOAT*>(sse->f4_curr_ptr->data());
		m_VoltCompStride = sse->f4_volt_ptr->stride(0) * 4;
		m_CurrCompStride = sse->f4_curr_ptr->stride(0) * 4;
		const size_t vx = sse->f4_volt_ptr->stride(1), vy = sse->f4_volt_ptr->stride(2), vz = sse->f4_volt_ptr->stride(3);
		const size_t cx = sse->f4_curr_ptr->stride(1), cy = sse->f4_curr_ptr->stride(2), cz = sse->f4_curr_ptr->stride(3);
		m_VoltOff.resize(order);
		m_CurrOff.resize(order);
		for (int o=0; o<order; ++o)
		{
			const size_t cnt = m_Op_Ext_Disp->m_LM_Count[o];
			unsigned int** pos = m_Op_Ext_Disp->m_LM_pos[o];
			if (m_Op_Ext_Disp->m_volt_ADE_On[o])
			{
				m_VoltOff[o].resize(cnt);
				for (size_t i=0; i<cnt; ++i)
				{
					const unsigned int z = pos[2][i];
					m_VoltOff[o][i] = (pos[0][i]*vx + pos[1][i]*vy + (z%numVec)*vz)*4 + (z/numVec);
				}
			}
			if (m_Op_Ext_Disp->m_curr_ADE_On[o])
			{
				m_CurrOff[o].resize(cnt);
				for (size_t i=0; i<cnt; ++i)
				{
					const unsigned int z = pos[2][i];
					m_CurrOff[o][i] = (pos[0][i]*cx + pos[1][i]*cy + (z%numVec)*cz)*4 + (z/numVec);
				}
			}
		}
	}
	else if (m_Eng->GetVoltageArray() && m_Eng->GetCurrentArray())
	{
		m_VoltBase = m_Eng->GetVoltageArray()->data();
		m_CurrBase = m_Eng->GetCurrentArray()->data();
		m_VoltCompStride = m_Eng->GetVoltageArray()->stride(0);
		m_CurrCompStride = m_Eng->GetCurrentArray()->stride(0);
		const size_t vx = m_Eng->GetVoltageArray()->stride(1), vy = m_Eng->GetVoltageArray()->stride(2), vz = m_Eng->GetVoltageArray()->stride(3);
		const size_t cx = m_Eng->GetCurrentArray()->stride(1), cy = m_Eng->GetCurrentArray()->stride(2), cz = m_Eng->GetCurrentArray()->stride(3);
		m_VoltOff.resize(order);
		m_CurrOff.resize(order);
		for (int o=0; o<order; ++o)
		{
			const size_t cnt = m_Op_Ext_Disp->m_LM_Count[o];
			unsigned int** pos = m_Op_Ext_Disp->m_LM_pos[o];
			if (m_Op_Ext_Disp->m_volt_ADE_On[o])
			{
				m_VoltOff[o].resize(cnt);
				for (size_t i=0; i<cnt; ++i)
					m_VoltOff[o][i] = pos[0][i]*vx + pos[1][i]*vy + pos[2][i]*vz;
			}
			if (m_Op_Ext_Disp->m_curr_ADE_On[o])
			{
				m_CurrOff[o].resize(cnt);
				for (size_t i=0; i<cnt; ++i)
					m_CurrOff[o][i] = pos[0][i]*cx + pos[1][i]*cy + pos[2][i]*cz;
			}
		}
	}
}

template <typename EngType>
void Engine_Ext_Dispersive::Apply2VoltagesImpl(EngType* eng, const Engine_Box* box, int threadID)
{
	if (box == NULL && threadID >= 0)
	{
		const int nt = (m_NrThreads > 0) ? m_NrThreads : 1;
		if (threadID >= nt)
			return;
		for (int o=0; o<m_Op_Ext_Disp->m_Order; ++o)
		{
			if (!m_Op_Ext_Disp->m_volt_ADE_On[o]) continue;
			const size_t cnt = m_Op_Ext_Disp->m_LM_Count[o];
			const size_t i0 = (cnt * (size_t)threadID) / (size_t)nt;
			const size_t i1 = (cnt * (size_t)(threadID + 1)) / (size_t)nt;
			if (m_VoltBase && o < (int)m_VoltOff.size() && m_VoltOff[o].size() == cnt)
			{
				const size_t* __restrict off = m_VoltOff[o].data();
				FDTD_FLOAT* __restrict v0 = m_VoltBase;
				FDTD_FLOAT* __restrict v1 = v0 + m_VoltCompStride;
				FDTD_FLOAT* __restrict v2 = v1 + m_VoltCompStride;
				const FDTD_FLOAT* __restrict a0 = volt_ADE[o][0];
				const FDTD_FLOAT* __restrict a1 = volt_ADE[o][1];
				const FDTD_FLOAT* __restrict a2 = volt_ADE[o][2];
				for (size_t i=i0; i<i1; ++i)
				{
					const size_t idx = off[i];
					v0[idx] -= a0[i];
					v1[idx] -= a1[i];
					v2[idx] -= a2[i];
				}
			}
			else
			{
				unsigned int **pos = m_Op_Ext_Disp->m_LM_pos[o];
				for (size_t i=i0; i<i1; ++i)
				{
					eng->EngType::SetVolt(0,pos[0][i],pos[1][i],pos[2][i], eng->EngType::GetVolt(0,pos[0][i],pos[1][i],pos[2][i]) - volt_ADE[o][0][i]);
					eng->EngType::SetVolt(1,pos[0][i],pos[1][i],pos[2][i], eng->EngType::GetVolt(1,pos[0][i],pos[1][i],pos[2][i]) - volt_ADE[o][1][i]);
					eng->EngType::SetVolt(2,pos[0][i],pos[1][i],pos[2][i], eng->EngType::GetVolt(2,pos[0][i],pos[1][i],pos[2][i]) - volt_ADE[o][2][i]);
				}
			}
		}
		return;
	}

	for (int o=0;o<m_Op_Ext_Disp->m_Order;++o)
	{
		if (m_Op_Ext_Disp->m_volt_ADE_On[o]==false) continue;

		unsigned int **pos = m_Op_Ext_Disp->m_LM_pos[o];

		m_Index.at(o).ForEach(box, [&](size_t i)
		{
			eng->EngType::SetVolt(0,pos[0][i],pos[1][i],pos[2][i],
				eng->EngType::GetVolt(0,pos[0][i],pos[1][i],pos[2][i]) - volt_ADE[o][0][i]
			);
			eng->EngType::SetVolt(1,pos[0][i],pos[1][i],pos[2][i],
				eng->EngType::GetVolt(1,pos[0][i],pos[1][i],pos[2][i]) - volt_ADE[o][1][i]
			);
			eng->EngType::SetVolt(2,pos[0][i],pos[1][i],pos[2][i],
				eng->EngType::GetVolt(2,pos[0][i],pos[1][i],pos[2][i]) - volt_ADE[o][2][i]
			);
		});
	}
}

void Engine_Ext_Dispersive::Apply2Voltages()
{
	ENG_DISPATCH_ARGS(Apply2VoltagesImpl, (const Engine_Box*)NULL, -1);
}

void Engine_Ext_Dispersive::Apply2Voltages(int threadID)
{
	ENG_DISPATCH_ARGS(Apply2VoltagesImpl, (const Engine_Box*)NULL, threadID);
}

template <typename EngType>
void Engine_Ext_Dispersive::Apply2CurrentImpl(EngType* eng, const Engine_Box* box, int threadID)
{
	if (box == NULL && threadID >= 0)
	{
		const int nt = (m_NrThreads > 0) ? m_NrThreads : 1;
		if (threadID >= nt)
			return;
		for (int o=0; o<m_Op_Ext_Disp->m_Order; ++o)
		{
			if (!m_Op_Ext_Disp->m_curr_ADE_On[o]) continue;
			const size_t cnt = m_Op_Ext_Disp->m_LM_Count[o];
			const size_t i0 = (cnt * (size_t)threadID) / (size_t)nt;
			const size_t i1 = (cnt * (size_t)(threadID + 1)) / (size_t)nt;
			if (m_CurrBase && o < (int)m_CurrOff.size() && m_CurrOff[o].size() == cnt)
			{
				const size_t* __restrict off = m_CurrOff[o].data();
				FDTD_FLOAT* __restrict c0 = m_CurrBase;
				FDTD_FLOAT* __restrict c1 = c0 + m_CurrCompStride;
				FDTD_FLOAT* __restrict c2 = c1 + m_CurrCompStride;
				const FDTD_FLOAT* __restrict a0 = curr_ADE[o][0];
				const FDTD_FLOAT* __restrict a1 = curr_ADE[o][1];
				const FDTD_FLOAT* __restrict a2 = curr_ADE[o][2];
				for (size_t i=i0; i<i1; ++i)
				{
					const size_t idx = off[i];
					c0[idx] -= a0[i];
					c1[idx] -= a1[i];
					c2[idx] -= a2[i];
				}
			}
			else
			{
				unsigned int **pos = m_Op_Ext_Disp->m_LM_pos[o];
				for (size_t i=i0; i<i1; ++i)
				{
					eng->EngType::SetCurr(0,pos[0][i],pos[1][i],pos[2][i], eng->EngType::GetCurr(0,pos[0][i],pos[1][i],pos[2][i]) - curr_ADE[o][0][i]);
					eng->EngType::SetCurr(1,pos[0][i],pos[1][i],pos[2][i], eng->EngType::GetCurr(1,pos[0][i],pos[1][i],pos[2][i]) - curr_ADE[o][1][i]);
					eng->EngType::SetCurr(2,pos[0][i],pos[1][i],pos[2][i], eng->EngType::GetCurr(2,pos[0][i],pos[1][i],pos[2][i]) - curr_ADE[o][2][i]);
				}
			}
		}
		return;
	}

	for (int o=0;o<m_Op_Ext_Disp->m_Order;++o)
	{
		if (m_Op_Ext_Disp->m_curr_ADE_On[o]==false) continue;

		unsigned int **pos = m_Op_Ext_Disp->m_LM_pos[o];

		m_Index.at(o).ForEach(box, [&](size_t i)
		{
			eng->EngType::SetCurr(0,pos[0][i],pos[1][i],pos[2][i],
				eng->EngType::GetCurr(0,pos[0][i],pos[1][i],pos[2][i]) - curr_ADE[o][0][i]
			);
			eng->EngType::SetCurr(1,pos[0][i],pos[1][i],pos[2][i],
				eng->EngType::GetCurr(1,pos[0][i],pos[1][i],pos[2][i]) - curr_ADE[o][1][i]
			);
			eng->EngType::SetCurr(2,pos[0][i],pos[1][i],pos[2][i],
				eng->EngType::GetCurr(2,pos[0][i],pos[1][i],pos[2][i]) - curr_ADE[o][2][i]
			);
		});
	}
}

void Engine_Ext_Dispersive::Apply2Current()
{
	ENG_DISPATCH_ARGS(Apply2CurrentImpl, (const Engine_Box*)NULL, -1);
}

void Engine_Ext_Dispersive::Apply2Current(int threadID)
{
	ENG_DISPATCH_ARGS(Apply2CurrentImpl, (const Engine_Box*)NULL, threadID);
}

void Engine_Ext_Dispersive::Apply2VoltagesBox(const Engine_Box& box, unsigned int ts)
{
	(void)ts;   // the update does not depend on the timestep
	ENG_DISPATCH_ARGS(Apply2VoltagesImpl, &box, -1);
}

void Engine_Ext_Dispersive::Apply2CurrentBox(const Engine_Box& box, unsigned int ts)
{
	(void)ts;   // the update does not depend on the timestep
	ENG_DISPATCH_ARGS(Apply2CurrentImpl, &box, -1);
}

void Engine_Ext_Dispersive::PrepareBoxes(const unsigned int numLines[3])
{
	for (int o=0; o<m_Op_Ext_Disp->m_Order; ++o)
		m_Index[o].Build(numLines);
}
