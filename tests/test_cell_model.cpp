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

/*
  Tests for CellModel_NodeSet, the lookup of the cell model from a mesh node
  to its index in an extension's cell list (the coefficients of a dispersive
  cell): for nodes added in ascending order, Find() must give each its index
  and -1 for every other node. The sets cover the word boundaries of the bit
  set (nodes 0, 63, 64, the last), empty and full words, and a sparse random
  set over many words.

  Run through ctest, see test_engine_plan.cpp. Exits non-zero and prints
  "FAIL: ..." per failed check.
*/

#include "FDTD/cell_model.h"
#include "FDTD/gpu_cell_model.h"
#include "FDTD/kernels/ext_ops.h"

#include <iostream>
#include <random>
#include <string>
#include <vector>

// Field offsets address all three components; the state can be larger still.
static_assert(GPU_FieldIndex32(1431655765ULL), "last grid that fits in 32 bits");
static_assert(!GPU_FieldIndex32(1431655766ULL), "first grid needing 64-bit offsets");
static_assert(!GPU_FieldIndex32(UINT64_MAX), "the size check must not overflow");

static int g_failures = 0;

static void Check(const std::string& name, size_t nodes, const std::vector<size_t>& members)
{
	CellModel_NodeSet set;
	set.Init(nodes);
	for (size_t lin : members)
		if (!set.Add(lin))
		{
			std::cerr << "FAIL: " << name << ": node " << lin << " added twice" << std::endl;
			++g_failures;
			return;
		}
	if (!members.empty() && set.Add(members.front()))
	{
		std::cerr << "FAIL: " << name << ": a node in the set added again" << std::endl;
		++g_failures;
	}
	set.Finish();
	std::vector<int64_t> expect(nodes, -1);
	for (size_t i=0; i<members.size(); ++i)
		expect[members[i]] = (int64_t)i;
	for (size_t lin=0; lin<nodes; ++lin)
		if (set.Find(lin)!=expect[lin])
		{
			std::cerr << "FAIL: " << name << ": Find(" << lin << ") = " << set.Find(lin) << ", expected " << expect[lin] << std::endl;
			++g_failures;
			return;
		}
}

//! Two steps of the main updates on a small grid of every kind of node, with offsets of type A
template <typename Index, typename A>
static std::vector<float> RunUpdates()
{
	const unsigned int nx = 4, ny = 5, nz = 6, nodes = nx*ny*nz;
	// small multiples of powers of two: exact, however the compiler contracts
	CM_Combo combos[5] = {};
	for (int k=0; k<5; ++k)
		for (int n=0; n<3; ++n)
		{
			const uint8_t cls[5] = {CM_LOSSLESS, CM_LOSSY, CM_UPML, CM_ZERO, CM_SKIP};
			combos[k].cls[n] = cls[k];
			combos[k].vv[n] = 0.5f;
			combos[k].m[n] = 1+n;
			combos[k].c[n].uvv = combos[k].c[n].ufo = 0.5f;
			combos[k].c[n].ufn = 1;
			combos[k].c[n].state = n;
		}
	combos[0].state = CM_LOSSLESS3;
	combos[2].state = CM_STATE;
	std::vector<Index> index(nodes);
	std::vector<uint32_t> slot(nodes);
	for (unsigned int i=0; i<nodes; ++i)
	{
		const unsigned int x = i/(ny*nz), y = (i/nz)%ny, z = i%nz;
		index[i] = ((x+1==nx) || (y+1==ny) || (z+1==nz)) ? 4 : (x + 2*y + 3*z)%4;
		slot[i] = i;
	}
	std::vector<float> state[2], gxy(nx*ny), gz(nz), field[2];
	CM_Field F[2] = {};
	for (unsigned int i=0; i<nx*ny; ++i)
		gxy[i] = 1 + i%3;
	for (unsigned int z=0; z<nz; ++z)
		gz[z] = 1 + z%2;
	for (int f=0; f<2; ++f)
	{
		state[f].assign(3*nodes, 1);
		for (unsigned int i=0; i<3*nodes; ++i)
			field[f].push_back((int)((i*(7+f))%11) - 5);
		F[f].combos = combos;
		F[f].slot = slot.data();
		F[f].state = state[f].data();
		F[f].numSlots = nodes;
		for (int n=0; n<3; ++n)
		{
			F[f].gxy[n] = gxy.data();
			F[f].gz[n] = gz.data();
		}
	}
	for (int f : {0, 1, 0, 1})
		for (unsigned int i=0; i<nodes; ++i)
		{
			const unsigned int x = i/(ny*nz), y = (i/nz)%ny, z = i%nz;
			if (f==0)
				cm_update_voltages<Index, A>(field[0].data(), field[1].data(), index.data(), F[0], nx, ny, nz, x, y, z);
			else
				cm_update_currents<Index, A>(field[1].data(), field[0].data(), index.data(), F[1], nx, ny, nz, x, y, z);
		}
	std::vector<float> all;
	for (const std::vector<float>* v : {&field[0], &field[1], &state[0], &state[1]})
		all.insert(all.end(), v->begin(), v->end());
	return all;
}

// Only the middle group belongs to the tile. Its delayed source must follow
// the large cancelling pair even when the timestep is beyond signed int range.
static void CheckGroupedExcitation()
{
	const uint64_t group[] = {0, 1, 6, 7};
	const uint32_t yz[] = {0, 2, 1, 2, 1, 3};
	const CM_PointFilter filter = {yz, group, 1, 2, 2, 3};
	const uint64_t index[] = {0, 1, 1, 1, 1, 1, 2};
	const float amp[] = {5, 1e8f, 1, -1e8f, 0.25f, 3, 7};
	const uint32_t ts = UINT32_MAX-1;
	const uint32_t delay[] = {0, 0, 0, 0, ts-1, ts+1, 0};
	const float signal[] = {1, 2};
	float field[3] = {};
	const Op_Excitation op = {field, index, amp, delay, signal, ts, 2, 0};
	for (unsigned int n=0; n<3; ++n)
		filter.Apply(op, n);
	if (field[0]!=0 || field[1]!=0.5f || field[2]!=0)
	{
		std::cerr << "FAIL: grouped source order, delay or tile filter" << std::endl;
		++g_failures;
	}
}

int main()
{
	CheckGroupedExcitation();
	// grids that need 64-bit offsets are too large for a test: the same kernels on a small one
	const std::vector<float> expect = RunUpdates<uint16_t, uint32_t>();
	if ((RunUpdates<uint16_t, uint64_t>()!=expect) || (RunUpdates<uint32_t, uint32_t>()!=expect) ||
	    (RunUpdates<uint32_t, uint64_t>()!=expect))
	{
		std::cerr << "FAIL: the updates depend on the type of the offsets or of the index" << std::endl;
		++g_failures;
	}
	Check("edges", 200, {0, 63, 64, 127, 128, 199});
	std::vector<size_t> full;
	for (size_t lin=64; lin<192; ++lin)
		full.push_back(lin);
	Check("full words", 256, full);
	Check("empty", 100, {});
	Check("one node", 1, {0});
	std::mt19937 rng(1);
	std::vector<size_t> sparse;
	for (size_t lin=0; lin<100000; ++lin)
		if (rng()%7==0)
			sparse.push_back(lin);
	Check("sparse", 100000, sparse);
	if (g_failures==0)
		std::cout << "test_cell_model: all checks passed" << std::endl;
	return g_failures ? 1 : 0;
}
