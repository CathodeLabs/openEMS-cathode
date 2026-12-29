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

#include "engine_ext_lorentzmaterial.h"
#include "operator_ext_lorentzmaterial.h"
#include "FDTD/engine_sse.h"

Engine_Ext_LorentzMaterial::Engine_Ext_LorentzMaterial(Operator_Ext_LorentzMaterial* op_ext_lorentz) : Engine_Ext_Dispersive(op_ext_lorentz)
{
	m_Op_Ext_Lor = op_ext_lorentz;
	m_Order = m_Op_Ext_Lor->GetDispersionOrder();
	int order = m_Op_Ext_Lor->m_Order;

	curr_Lor_ADE = new FDTD_FLOAT**[order];
	volt_Lor_ADE = new FDTD_FLOAT**[order];
	for (int o=0;o<order;++o)
	{
		curr_Lor_ADE[o] = new FDTD_FLOAT*[3];
		volt_Lor_ADE[o] = new FDTD_FLOAT*[3];
		for (int n=0; n<3; ++n)
		{
			if (m_Op_Ext_Lor->m_curr_Lor_ADE_On[o]==true)
			{
				curr_Lor_ADE[o][n] = new FDTD_FLOAT[m_Op_Ext_Lor->m_LM_Count[o]];
				for (size_t i=0; i<m_Op_Ext_Lor->m_LM_Count[o]; ++i)
					curr_Lor_ADE[o][n][i]=0.0;
			}
			else
				curr_Lor_ADE[o][n] = NULL;

			if (m_Op_Ext_Lor->m_volt_Lor_ADE_On[o]==true)
			{
				volt_Lor_ADE[o][n] = new FDTD_FLOAT[m_Op_Ext_Lor->m_LM_Count[o]];
				for (size_t i=0; i<m_Op_Ext_Lor->m_LM_Count[o]; ++i)
					volt_Lor_ADE[o][n][i]=0.0;
			}
			else
				volt_Lor_ADE[o][n] = NULL;
		}
	}
}

Engine_Ext_LorentzMaterial::~Engine_Ext_LorentzMaterial()
{
	if (curr_Lor_ADE==NULL && volt_Lor_ADE==NULL)
		return;

	for (int o=0;o<m_Op_Ext_Lor->m_Order;++o)
	{
		for (int n=0; n<3; ++n)
		{
			delete[] curr_Lor_ADE[o][n];
			delete[] volt_Lor_ADE[o][n];
		}
		delete[] curr_Lor_ADE[o];
		delete[] volt_Lor_ADE[o];
	}
	delete[] curr_Lor_ADE;
	curr_Lor_ADE=NULL;

	delete[] volt_Lor_ADE;
	volt_Lor_ADE=NULL;
}

template <typename EngType>
void Engine_Ext_LorentzMaterial::DoPreVoltageUpdatesImpl(EngType* eng, const Engine_Box* box, int threadID)
{
	if (box == NULL && threadID >= 0)
	{
		const int nt = (m_NrThreads > 0) ? m_NrThreads : 1;
		if (threadID >= nt)
			return;
		for (int o=0; o<m_Order; ++o)
		{
			if (!m_Op_Ext_Lor->m_volt_ADE_On[o]) continue;
			const size_t cnt = m_Op_Ext_Lor->m_LM_Count[o];
			const size_t i0 = (cnt * (size_t)threadID) / (size_t)nt;
			const size_t i1 = (cnt * (size_t)(threadID + 1)) / (size_t)nt;
			const bool direct = (m_VoltBase != nullptr) && (o < (int)m_VoltOff.size()) && (m_VoltOff[o].size() == cnt);
			if (direct)
			{
				const size_t* __restrict off = m_VoltOff[o].data();
				const FDTD_FLOAT* __restrict v0 = m_VoltBase;
				const FDTD_FLOAT* __restrict v1 = v0 + m_VoltCompStride;
				const FDTD_FLOAT* __restrict v2 = v1 + m_VoltCompStride;
				FDTD_FLOAT* __restrict va0 = volt_ADE[o][0], * __restrict va1 = volt_ADE[o][1], * __restrict va2 = volt_ADE[o][2];
				const FDTD_FLOAT* __restrict vi0 = m_Op_Ext_Lor->v_int_ADE[o][0], * __restrict vi1 = m_Op_Ext_Lor->v_int_ADE[o][1], * __restrict vi2 = m_Op_Ext_Lor->v_int_ADE[o][2];
				const FDTD_FLOAT* __restrict ve0 = m_Op_Ext_Lor->v_ext_ADE[o][0], * __restrict ve1 = m_Op_Ext_Lor->v_ext_ADE[o][1], * __restrict ve2 = m_Op_Ext_Lor->v_ext_ADE[o][2];
				if (m_Op_Ext_Lor->m_volt_Lor_ADE_On[o])
				{
					FDTD_FLOAT* __restrict vl0 = volt_Lor_ADE[o][0], * __restrict vl1 = volt_Lor_ADE[o][1], * __restrict vl2 = volt_Lor_ADE[o][2];
					const FDTD_FLOAT* __restrict kl0 = m_Op_Ext_Lor->v_Lor_ADE[o][0], * __restrict kl1 = m_Op_Ext_Lor->v_Lor_ADE[o][1], * __restrict kl2 = m_Op_Ext_Lor->v_Lor_ADE[o][2];
					for (size_t i=i0; i<i1; ++i)
					{
						const size_t idx = off[i];
						vl0[i] += kl0[i] * va0[i]; va0[i] *= vi0[i]; va0[i] += ve0[i] * (v0[idx] - vl0[i]);
						vl1[i] += kl1[i] * va1[i]; va1[i] *= vi1[i]; va1[i] += ve1[i] * (v1[idx] - vl1[i]);
						vl2[i] += kl2[i] * va2[i]; va2[i] *= vi2[i]; va2[i] += ve2[i] * (v2[idx] - vl2[i]);
					}
				}
				else
				{
					for (size_t i=i0; i<i1; ++i)
					{
						const size_t idx = off[i];
						va0[i] *= vi0[i]; va0[i] += ve0[i] * v0[idx];
						va1[i] *= vi1[i]; va1[i] += ve1[i] * v1[idx];
						va2[i] *= vi2[i]; va2[i] += ve2[i] * v2[idx];
					}
				}
			}
			else
			{
				unsigned int **pos = m_Op_Ext_Lor->m_LM_pos[o];
				if (m_Op_Ext_Lor->m_volt_Lor_ADE_On[o])
				{
					for (size_t i=i0; i<i1; ++i)
					{
						for (int n=0; n<3; ++n)
						{
							volt_Lor_ADE[o][n][i] += m_Op_Ext_Lor->v_Lor_ADE[o][n][i]*volt_ADE[o][n][i];
							volt_ADE[o][n][i] *= m_Op_Ext_Lor->v_int_ADE[o][n][i];
							volt_ADE[o][n][i] += m_Op_Ext_Lor->v_ext_ADE[o][n][i] * (eng->EngType::GetVolt(n,pos[0][i],pos[1][i],pos[2][i])-volt_Lor_ADE[o][n][i]);
						}
					}
				}
				else
				{
					for (size_t i=i0; i<i1; ++i)
					{
						for (int n=0; n<3; ++n)
						{
							volt_ADE[o][n][i] *= m_Op_Ext_Lor->v_int_ADE[o][n][i];
							volt_ADE[o][n][i] += m_Op_Ext_Lor->v_ext_ADE[o][n][i] * eng->EngType::GetVolt(n,pos[0][i],pos[1][i],pos[2][i]);
						}
					}
				}
			}
		}
		return;
	}

	for (int o=0;o<m_Order;++o)
	{
		if (m_Op_Ext_Lor->m_volt_ADE_On[o]==false) continue;

		unsigned int **pos = m_Op_Ext_Lor->m_LM_pos[o];

		if (m_Op_Ext_Lor->m_volt_Lor_ADE_On[o])
		{
			m_Index.at(o).ForEach(box, [&](size_t i)
			{
				volt_Lor_ADE[o][0][i]+=m_Op_Ext_Lor->v_Lor_ADE[o][0][i]*volt_ADE[o][0][i];
				volt_ADE[o][0][i] *= m_Op_Ext_Lor->v_int_ADE[o][0][i];
				volt_ADE[o][0][i] += m_Op_Ext_Lor->v_ext_ADE[o][0][i] * (eng->EngType::GetVolt(0,pos[0][i],pos[1][i],pos[2][i])-volt_Lor_ADE[o][0][i]);

				volt_Lor_ADE[o][1][i]+=m_Op_Ext_Lor->v_Lor_ADE[o][1][i]*volt_ADE[o][1][i];
				volt_ADE[o][1][i] *= m_Op_Ext_Lor->v_int_ADE[o][1][i];
				volt_ADE[o][1][i] += m_Op_Ext_Lor->v_ext_ADE[o][1][i] * (eng->EngType::GetVolt(1,pos[0][i],pos[1][i],pos[2][i])-volt_Lor_ADE[o][1][i]);

				volt_Lor_ADE[o][2][i]+=m_Op_Ext_Lor->v_Lor_ADE[o][2][i]*volt_ADE[o][2][i];
				volt_ADE[o][2][i] *= m_Op_Ext_Lor->v_int_ADE[o][2][i];
				volt_ADE[o][2][i] += m_Op_Ext_Lor->v_ext_ADE[o][2][i] * (eng->EngType::GetVolt(2,pos[0][i],pos[1][i],pos[2][i])-volt_Lor_ADE[o][2][i]);
			});
		}
		else
		{
			m_Index.at(o).ForEach(box, [&](size_t i)
			{
				volt_ADE[o][0][i] *= m_Op_Ext_Lor->v_int_ADE[o][0][i];
				volt_ADE[o][0][i] += m_Op_Ext_Lor->v_ext_ADE[o][0][i] * eng->EngType::GetVolt(0,pos[0][i],pos[1][i],pos[2][i]);

				volt_ADE[o][1][i] *= m_Op_Ext_Lor->v_int_ADE[o][1][i];
				volt_ADE[o][1][i] += m_Op_Ext_Lor->v_ext_ADE[o][1][i] * eng->EngType::GetVolt(1,pos[0][i],pos[1][i],pos[2][i]);

				volt_ADE[o][2][i] *= m_Op_Ext_Lor->v_int_ADE[o][2][i];
				volt_ADE[o][2][i] += m_Op_Ext_Lor->v_ext_ADE[o][2][i] * eng->EngType::GetVolt(2,pos[0][i],pos[1][i],pos[2][i]);
			});
		}
	}
}

void Engine_Ext_LorentzMaterial::DoPreVoltageUpdates()
{
	ENG_DISPATCH_ARGS(DoPreVoltageUpdatesImpl, (const Engine_Box*)NULL, -1);
}

void Engine_Ext_LorentzMaterial::DoPreVoltageUpdates(int threadID)
{
	ENG_DISPATCH_ARGS(DoPreVoltageUpdatesImpl, (const Engine_Box*)NULL, threadID);
}

template <typename EngType>
void Engine_Ext_LorentzMaterial::DoPreCurrentUpdatesImpl(EngType* eng, const Engine_Box* box, int threadID)
{
	if (box == NULL && threadID >= 0)
	{
		const int nt = (m_NrThreads > 0) ? m_NrThreads : 1;
		if (threadID >= nt)
			return;
		for (int o=0; o<m_Order; ++o)
		{
			if (!m_Op_Ext_Lor->m_curr_ADE_On[o]) continue;
			const size_t cnt = m_Op_Ext_Lor->m_LM_Count[o];
			const size_t i0 = (cnt * (size_t)threadID) / (size_t)nt;
			const size_t i1 = (cnt * (size_t)(threadID + 1)) / (size_t)nt;
			const bool direct = (m_CurrBase != nullptr) && (o < (int)m_CurrOff.size()) && (m_CurrOff[o].size() == cnt);
			if (direct)
			{
				const size_t* __restrict off = m_CurrOff[o].data();
				const FDTD_FLOAT* __restrict c0 = m_CurrBase;
				const FDTD_FLOAT* __restrict c1 = c0 + m_CurrCompStride;
				const FDTD_FLOAT* __restrict c2 = c1 + m_CurrCompStride;
				FDTD_FLOAT* __restrict ca0 = curr_ADE[o][0], * __restrict ca1 = curr_ADE[o][1], * __restrict ca2 = curr_ADE[o][2];
				const FDTD_FLOAT* __restrict ci0 = m_Op_Ext_Lor->i_int_ADE[o][0], * __restrict ci1 = m_Op_Ext_Lor->i_int_ADE[o][1], * __restrict ci2 = m_Op_Ext_Lor->i_int_ADE[o][2];
				const FDTD_FLOAT* __restrict ce0 = m_Op_Ext_Lor->i_ext_ADE[o][0], * __restrict ce1 = m_Op_Ext_Lor->i_ext_ADE[o][1], * __restrict ce2 = m_Op_Ext_Lor->i_ext_ADE[o][2];
				if (m_Op_Ext_Lor->m_curr_Lor_ADE_On[o])
				{
					FDTD_FLOAT* __restrict cl0 = curr_Lor_ADE[o][0], * __restrict cl1 = curr_Lor_ADE[o][1], * __restrict cl2 = curr_Lor_ADE[o][2];
					const FDTD_FLOAT* __restrict kl0 = m_Op_Ext_Lor->i_Lor_ADE[o][0], * __restrict kl1 = m_Op_Ext_Lor->i_Lor_ADE[o][1], * __restrict kl2 = m_Op_Ext_Lor->i_Lor_ADE[o][2];
					for (size_t i=i0; i<i1; ++i)
					{
						const size_t idx = off[i];
						cl0[i] += kl0[i] * ca0[i]; ca0[i] *= ci0[i]; ca0[i] += ce0[i] * (c0[idx] - cl0[i]);
						cl1[i] += kl1[i] * ca1[i]; ca1[i] *= ci1[i]; ca1[i] += ce1[i] * (c1[idx] - cl1[i]);
						cl2[i] += kl2[i] * ca2[i]; ca2[i] *= ci2[i]; ca2[i] += ce2[i] * (c2[idx] - cl2[i]);
					}
				}
				else
				{
					for (size_t i=i0; i<i1; ++i)
					{
						const size_t idx = off[i];
						ca0[i] *= ci0[i]; ca0[i] += ce0[i] * c0[idx];
						ca1[i] *= ci1[i]; ca1[i] += ce1[i] * c1[idx];
						ca2[i] *= ci2[i]; ca2[i] += ce2[i] * c2[idx];
					}
				}
			}
			else
			{
				unsigned int **pos = m_Op_Ext_Lor->m_LM_pos[o];
				if (m_Op_Ext_Lor->m_curr_Lor_ADE_On[o])
				{
					for (size_t i=i0; i<i1; ++i)
						for (int n=0; n<3; ++n)
						{
							curr_Lor_ADE[o][n][i] += m_Op_Ext_Lor->i_Lor_ADE[o][n][i]*curr_ADE[o][n][i];
							curr_ADE[o][n][i] *= m_Op_Ext_Lor->i_int_ADE[o][n][i];
							curr_ADE[o][n][i] += m_Op_Ext_Lor->i_ext_ADE[o][n][i] * (eng->EngType::GetCurr(n,pos[0][i],pos[1][i],pos[2][i])-curr_Lor_ADE[o][n][i]);
						}
				}
				else
				{
					for (size_t i=i0; i<i1; ++i)
						for (int n=0; n<3; ++n)
						{
							curr_ADE[o][n][i] *= m_Op_Ext_Lor->i_int_ADE[o][n][i];
							curr_ADE[o][n][i] += m_Op_Ext_Lor->i_ext_ADE[o][n][i] * eng->EngType::GetCurr(n,pos[0][i],pos[1][i],pos[2][i]);
						}
				}
			}
		}
		return;
	}

	for (int o=0;o<m_Order;++o)
	{
		if (m_Op_Ext_Lor->m_curr_ADE_On[o]==false) continue;

		unsigned int **pos = m_Op_Ext_Lor->m_LM_pos[o];

		if (m_Op_Ext_Lor->m_curr_Lor_ADE_On[o])
		{
			m_Index.at(o).ForEach(box, [&](size_t i)
			{
				curr_Lor_ADE[o][0][i]+=m_Op_Ext_Lor->i_Lor_ADE[o][0][i]*curr_ADE[o][0][i];
				curr_ADE[o][0][i] *= m_Op_Ext_Lor->i_int_ADE[o][0][i];
				curr_ADE[o][0][i] += m_Op_Ext_Lor->i_ext_ADE[o][0][i] * (eng->EngType::GetCurr(0,pos[0][i],pos[1][i],pos[2][i])-curr_Lor_ADE[o][0][i]);

				curr_Lor_ADE[o][1][i]+=m_Op_Ext_Lor->i_Lor_ADE[o][1][i]*curr_ADE[o][1][i];
				curr_ADE[o][1][i] *= m_Op_Ext_Lor->i_int_ADE[o][1][i];
				curr_ADE[o][1][i] += m_Op_Ext_Lor->i_ext_ADE[o][1][i] * (eng->EngType::GetCurr(1,pos[0][i],pos[1][i],pos[2][i])-curr_Lor_ADE[o][1][i]);

				curr_Lor_ADE[o][2][i]+=m_Op_Ext_Lor->i_Lor_ADE[o][2][i]*curr_ADE[o][2][i];
				curr_ADE[o][2][i] *= m_Op_Ext_Lor->i_int_ADE[o][2][i];
				curr_ADE[o][2][i] += m_Op_Ext_Lor->i_ext_ADE[o][2][i] * (eng->EngType::GetCurr(2,pos[0][i],pos[1][i],pos[2][i])-curr_Lor_ADE[o][2][i]);
			});
		}
		else
		{
			m_Index.at(o).ForEach(box, [&](size_t i)
			{
				curr_ADE[o][0][i] *= m_Op_Ext_Lor->i_int_ADE[o][0][i];
				curr_ADE[o][0][i] += m_Op_Ext_Lor->i_ext_ADE[o][0][i] * eng->EngType::GetCurr(0,pos[0][i],pos[1][i],pos[2][i]);

				curr_ADE[o][1][i] *= m_Op_Ext_Lor->i_int_ADE[o][1][i];
				curr_ADE[o][1][i] += m_Op_Ext_Lor->i_ext_ADE[o][1][i] * eng->EngType::GetCurr(1,pos[0][i],pos[1][i],pos[2][i]);

				curr_ADE[o][2][i] *= m_Op_Ext_Lor->i_int_ADE[o][2][i];
				curr_ADE[o][2][i] += m_Op_Ext_Lor->i_ext_ADE[o][2][i] * eng->EngType::GetCurr(2,pos[0][i],pos[1][i],pos[2][i]);
			});
		}
	}
}

void Engine_Ext_LorentzMaterial::DoPreCurrentUpdates()
{
	ENG_DISPATCH_ARGS(DoPreCurrentUpdatesImpl, (const Engine_Box*)NULL, -1);
}

void Engine_Ext_LorentzMaterial::DoPreCurrentUpdates(int threadID)
{
	ENG_DISPATCH_ARGS(DoPreCurrentUpdatesImpl, (const Engine_Box*)NULL, threadID);
}

void Engine_Ext_LorentzMaterial::DoPreVoltageUpdatesBox(const Engine_Box& box, unsigned int ts)
{
	(void)ts;   // the update does not depend on the timestep
	ENG_DISPATCH_ARGS(DoPreVoltageUpdatesImpl, &box, -1);
}

void Engine_Ext_LorentzMaterial::DoPreCurrentUpdatesBox(const Engine_Box& box, unsigned int ts)
{
	(void)ts;   // the update does not depend on the timestep
	ENG_DISPATCH_ARGS(DoPreCurrentUpdatesImpl, &box, -1);
}

size_t Engine_Ext_LorentzMaterial::BoxBytes() const
{
	size_t bytes = 0;
	for (int o=0; o<m_Op_Ext_Lor->m_Order; ++o)
		bytes += m_Op_Ext_Lor->m_LM_Count.at(o) * (3*sizeof(unsigned int) + 3*10*sizeof(FDTD_FLOAT));
	return bytes;
}
