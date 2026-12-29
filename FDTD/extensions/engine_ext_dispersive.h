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

#ifndef ENGINE_EXT_DISPERSIVE_H
#define ENGINE_EXT_DISPERSIVE_H

#include "engine_extension.h"
#include "engine_ext_cellindex.h"
#include "FDTD/engine.h"
#include "FDTD/operator.h"
#include "engine_extension_dispatcher.h"

class Operator_Ext_Dispersive;

class Engine_Ext_Dispersive : public Engine_Extension
{
public:
	Engine_Ext_Dispersive(Operator_Ext_Dispersive* op_ext_disp);
	virtual ~Engine_Ext_Dispersive();

	virtual void Apply2Voltages();
	virtual void Apply2Voltages(int threadID);
	virtual void Apply2Current();
	virtual void Apply2Current(int threadID);
	virtual void SetNumberOfThreads(int nrThread);
	virtual void SetEngine(Engine* eng);

	//! cell-local updates: per box the cells in it, found through m_Index
	virtual bool SupportsBoxes() const {return true;}
	virtual void PrepareBoxes(const unsigned int numLines[3]);
	virtual void Apply2VoltagesBox(const Engine_Box& box, unsigned int ts);
	virtual void Apply2CurrentBox(const Engine_Box& box, unsigned int ts);

protected:
	template <typename EngType>
	void Apply2VoltagesImpl(EngType* eng, const Engine_Box* box, int threadID = -1);

	template <typename EngType>
	void Apply2CurrentImpl(EngType* eng, const Engine_Box* box, int threadID = -1);

	void BuildFlatOffsets();

	Operator_Ext_Dispersive* m_Op_Ext_Disp;

	//! Dispersive order
	int m_Order;

	//! ADE currents
	// Array setup: curr_ADE[N_order][direction][mesh_pos]
	FDTD_FLOAT ***curr_ADE;

	//! ADE voltages
	// Array setup: volt_ADE[N_order][direction][mesh_pos]
	FDTD_FLOAT ***volt_ADE;

	//! per order the cells of m_Op_Ext_Disp->m_LM_pos, by box
	std::vector<Engine_Ext_CellIndex> m_Index;

	//! Precomputed flat float offsets into volt/curr arrays for direct O(1) indexed access (zero div/mod on Engine_sse!)
	std::vector< std::vector<size_t> > m_VoltOff;
	std::vector< std::vector<size_t> > m_CurrOff;
	size_t m_VoltCompStride = 0;
	size_t m_CurrCompStride = 0;
	FDTD_FLOAT* m_VoltBase = nullptr;
	FDTD_FLOAT* m_CurrBase = nullptr;
};

#endif // ENGINE_EXT_DISPERSIVE_H
