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

#include "gpu_cell_model.h"
#include "cell_model.h"
#include "tools/useful.h"

#include <unordered_map>
#include <cstring>
#include <stdexcept>
#include <algorithm>

#include <cstddef>

// the kernels read the classes of the model as they are (kernels/cell_update.h)
static_assert(CM_ZERO==(int)CellModel_Set::ZERO && CM_LOSSLESS==(int)CellModel_Set::LOSSLESS && CM_LOSSY==(int)CellModel_Set::LOSSY
              && CM_UPML==(int)CellModel_Set::UPML && CM_DISP==(int)CellModel_Set::DISP
              && CM_UPML_PROFILE==(int)CellModel_Set::UPML_PROFILE,
              "CM_* and CellModel_Set::Class differ");
// the layout of the shared structs on 64 bit hosts, which the Metal kernels share (8 byte pointers
// there): a change must hold for MSL too, so it shows here
constexpr bool CM_HOST64 = (sizeof(void*)==8);
static_assert(!CM_HOST64 || (sizeof(CM_Comp)==24 && offsetof(CM_Comp, p0)==16 && offsetof(CM_Comp, state)==20
                             && offsetof(CM_Comp, nd)==23), "CM_Comp: a layout the MSL side does not share");
static_assert(!CM_HOST64 || (sizeof(CM_Combo)==100 && offsetof(CM_Combo, vv)==4 && offsetof(CM_Combo, m)==16
                             && offsetof(CM_Combo, c)==28), "CM_Combo: a layout the MSL side does not share");
static_assert(!CM_HOST64 || (sizeof(CM_Field)==128 && offsetof(CM_Field, numSlots)==24 && offsetof(CM_Field, gxy)==80
                             && offsetof(CM_Field, gz)==104),
              "CM_Field: a layout the MSL side does not share");

namespace
{
//! the floats of state a component of class \a s needs per node
unsigned int StateFloats(const CellModel_Set& s, const std::vector<CellModel_Pole>& poles)
{
	switch (s.cls)
	{
	case CellModel_Set::UPML:
	case CellModel_Set::UPML_PROFILE:
		return 1;
	case CellModel_Set::DISP:
	{
		unsigned int f = s.nd;
		for (unsigned int p=0; p<s.nl; ++p)
			f += (poles[s.offset+p].k_lor!=0) ? 2 : 1;
		return f;
	}
	default:
		return 0;
	}
}

//! a combination by its set ids and run offsets: equal keys give equal combinations
struct ComboKey
{
	uint32_t set[3];
	int32_t p0[3];
	bool operator==(const ComboKey& o) const {return std::memcmp(this, &o, sizeof(ComboKey))==0;}
};
struct ComboHash
{
	size_t operator()(const ComboKey& k) const
	{
		uint64_t h = 1469598103934665603ull;
		const uint32_t* w = (const uint32_t*)&k;
		for (size_t n=0; n<sizeof(ComboKey)/4; ++n)
			h = (h ^ w[n])*1099511628211ull;
		return (size_t)h;
	}
};
}

GPU_CellModel::GPU_CellModel(const CellModel& model, const unsigned int lines[3])
{
	for (int a=0; a<3; ++a)
		numLines[a] = lines[a];
	const size_t nodes = (size_t)numLines[0]*numLines[1]*numLines[2];
	const unsigned int nx = numLines[0], ny = numLines[1], nz = numLines[2];

	for (int f=0; f<2; ++f)
	{
		Field& F = field[f];
		// the global pole and profile offsets of each component
		const CellModel_Component* comp[3];
		uint32_t pole_base[3], prof_base[3];
		for (int n=0; n<3; ++n)
		{
			const CellModel_Component& c = model.Component(f, n);
			if (c.first.size()!=(size_t)nx*ny+1)
				throw std::runtime_error("GPU_CellModel: the cell model is not built along z (split x, mid y)");
			comp[n] = &c;
			pole_base[n] = (uint32_t)F.poles.size();
			for (const CellModel_Pole& p : c.poles)
				F.poles.push_back({p.k_int, p.k_ext, p.k_lor});
			prof_base[n] = (uint32_t)F.profile[0].size();
			for (int q=0; q<5; ++q)
				F.profile[q].insert(F.profile[q].end(), c.profile[q].begin(), c.profile[q].end());
			const std::vector<double>& gx = model.G(f, n, 0);
			const std::vector<double>& gy = model.G(f, n, 1);
			F.gx[n].assign(gx.begin(), gx.end());
			F.gy[n].assign(gy.begin(), gy.end());
			F.gxy[n].resize((size_t)nx*ny);
			for (unsigned int x=0; x<nx; ++x)
				for (unsigned int y=0; y<ny; ++y)
					F.gxy[n][(size_t)x*ny + y] = (float)(gx[x]*gy[y]);
			const std::vector<double>& gz = model.G(f, n, 2);
			F.gz[n].assign(gz.begin(), gz.end());
		}
		// the offsets of the combinations (CM_Comp::p0) are 32 bit with sign
		if ((F.profile[0].size() > INT32_MAX) || (F.poles.size() > INT32_MAX))
			throw std::length_error("GPU_CellModel: more than 2^31 cells of UPML profiles or dispersive poles in a field");

		// per line, the segments along z on which none of the three components changes its run: one
		// combination each (no per node copy of the runs). Parallelized across lines with per-thread
		// combo tables merged in deterministic chunk order.
		const size_t totalLines = (size_t)nx*ny;
		const unsigned int numThreads = (totalLines >= 256) ? std::min<unsigned int>(AvailableThreads(), (unsigned int)(totalLines/64)) : 1u;
		struct ThreadPart
		{
			std::unordered_map<ComboKey, uint32_t, ComboHash> ids;
			std::vector<ComboKey> keys;
			std::vector<CM_Combo> combos;
			std::vector<unsigned int> slot_floats;
			unsigned int maxSlotFloats = 0;
			uint64_t numSlots = 0;
			size_t lineBegin = 0, lineEnd = 0;
		};
		std::vector<ThreadPart> parts(numThreads);
		F.index.resize(nodes);

		ParallelFor(totalLines, numThreads, [&](unsigned int t, size_t begin, size_t end) {
			ThreadPart& P = parts[t];
			P.lineBegin = begin;
			P.lineEnd = end;
			for (size_t line=begin; line<end; ++line)
			{
				uint64_t r[3];
				for (int n=0; n<3; ++n)
					r[n] = comp[n]->first[line];
				uint32_t* dst = F.index.data() + line*nz;
				for (uint32_t z=0; z<nz; )
				{
					ComboKey key;
					uint32_t z1 = nz;
					for (int n=0; n<3; ++n)
					{
						const CellModel_Component& c = *comp[n];
						while ((r[n]<c.first[line+1]) && (c.runs[r[n]].stop<=z))
							++r[n];
						key.set[n] = UINT32_MAX;
						key.p0[n] = 0;
						if (r[n]==c.first[line+1])
							continue;
						const CellModel_Run& run = c.runs[r[n]];
						if (run.start>z)
						{
							z1 = std::min(z1, run.start);
							continue;
						}
						z1 = std::min(z1, run.stop);
						const CellModel_Set& set = c.sets[run.set];
						key.set[n] = run.set;
						key.p0[n] = (set.cls==CellModel_Set::UPML_PROFILE) ? (int32_t)(prof_base[n] + set.offset) - (int32_t)run.start
						          : ((set.cls==CellModel_Set::DISP) ? (int32_t)(pole_base[n] + set.offset) : 0);
					}

					uint32_t id;
					auto it = P.ids.find(key);
					if (it!=P.ids.end())
						id = it->second;
					else
					{
						CM_Combo cb;
						std::memset(&cb, 0, sizeof(cb));
						unsigned int floats = 0;
						for (int n=0; n<3; ++n)
						{
							CM_Comp& cc = cb.c[n];
							if (key.set[n]==UINT32_MAX)
							{
								cb.cls[n] = CM_SKIP;
								continue;
							}
							const CellModel_Set& set = comp[n]->sets[key.set[n]];
							cb.cls[n] = (uint8_t)set.cls;
							cb.m[n] = (float)set.m;
							cb.vv[n] = set.vv;
							cc.uvv = set.uvv;
							cc.ufo = set.ufo;
							cc.ufn = set.ufn;
							cc.share = set.share;
							cc.nl = set.nl;
							cc.nd = set.nd;
							cc.p0 = key.p0[n];
							cc.state = (uint16_t)floats;
							floats += StateFloats(set, comp[n]->poles);
						}
						cb.state = (floats>0) ? CM_STATE : 0;
						if ((cb.cls[0]==CM_LOSSLESS) && (cb.cls[1]==CM_LOSSLESS) && (cb.cls[2]==CM_LOSSLESS))
							cb.state |= CM_LOSSLESS3;
						id = (uint32_t)P.combos.size();
						P.ids.emplace(key, id);
						P.keys.push_back(key);
						P.combos.push_back(cb);
						P.slot_floats.push_back(floats);
						P.maxSlotFloats = std::max(P.maxSlotFloats, floats);
					}

					std::fill(dst + z, dst + z1, id);
					if (P.slot_floats[id]>0)
						P.numSlots += (z1-z);
					z = z1;
				}
			}
		});

		// Merge per-thread combo tables in ascending chunk order and compute slot prefix sums
		std::unordered_map<ComboKey, uint32_t, ComboHash> ids;
		std::vector<unsigned int> slot_floats;
		std::vector<std::vector<uint32_t>> remap(numThreads);
		std::vector<uint64_t> slotBase(numThreads, 0);
		uint64_t totalSlots = 0;
		for (unsigned int t=0; t<numThreads; ++t)
		{
			const ThreadPart& P = parts[t];
			slotBase[t] = totalSlots;
			totalSlots += P.numSlots;
			F.slotFloats = std::max(F.slotFloats, P.maxSlotFloats);
			remap[t].resize(P.combos.size());
			for (size_t k=0; k<P.combos.size(); ++k)
			{
				auto it = ids.find(P.keys[k]);
				if (it!=ids.end())
					remap[t][k] = it->second;
				else
				{
					const uint32_t gid = (uint32_t)F.combos.size();
					ids.emplace(P.keys[k], gid);
					F.combos.push_back(P.combos[k]);
					slot_floats.push_back(P.slot_floats[k]);
					remap[t][k] = gid;
				}
			}
		}
		if (totalSlots > UINT32_MAX)
			throw std::length_error("GPU_CellModel: more than 2^32-1 nodes with state (UPML, dispersive materials) in a field");
		F.numSlots = totalSlots;
		if (totalSlots > 0)
			F.slot.resize(nodes);

		// Parallel remap indices (and assign state slots in exact node order)
		ParallelFor(numThreads, numThreads, [&](unsigned int, size_t t0, size_t t1) {
			for (size_t t=t0; t<t1; ++t)
			{
				const ThreadPart& P = parts[t];
				if (P.lineBegin>=P.lineEnd)
					continue;
				const std::vector<uint32_t>& rmap = remap[t];
				const size_t i0 = P.lineBegin*nz;
				const size_t i1 = P.lineEnd*nz;
				uint32_t* idx = F.index.data();
				bool identity = true;
				for (size_t k=0; k<rmap.size(); ++k)
					if (rmap[k]!=k) { identity = false; break; }
				if (totalSlots == 0)
				{
					if (!identity)
						for (size_t i=i0; i<i1; ++i)
							idx[i] = rmap[idx[i]];
				}
				else
				{
					uint32_t* sl = F.slot.data();
					uint32_t nextSlot = (uint32_t)slotBase[t];
					for (size_t i=i0; i<i1; ++i)
					{
						const uint32_t gid = identity ? idx[i] : (idx[i] = rmap[idx[i]]);
						sl[i] = (slot_floats[gid]>0) ? nextSlot++ : UINT32_MAX;
					}
				}
			}
		});
	}
}

double GPU_CellModel::NodeBytes() const
{
	const double nodes = (double)numLines[0]*numLines[1]*numLines[2];
	double bytes = 6*sizeof(float);
	for (int f=0; f<2; ++f)
	{
		const Field& F = field[f];
		bytes += Index16() ? sizeof(uint16_t) : sizeof(uint32_t);
		if (!F.slot.empty())
			bytes += sizeof(uint32_t) + (double)F.numSlots*F.slotFloats*sizeof(float)/nodes;
	}
	return bytes;
}
