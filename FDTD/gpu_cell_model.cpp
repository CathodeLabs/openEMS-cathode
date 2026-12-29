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
#include "tools/global.h"
#include "tools/useful.h"

#include <array>
#include <iostream>
#include <map>
#include <tuple>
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

//! the combination of the component sets \a set (NULL: not updated) with the offsets \a p0 into \a cb; returns its floats of state
unsigned int MakeCombo(const CellModel_Set* const set[3], const int32_t p0[3], const std::vector<CellModel_Pole>* const poles[3], CM_Combo& cb)
{
	std::memset(&cb, 0, sizeof(cb));
	unsigned int floats = 0;
	for (int n=0; n<3; ++n)
	{
		CM_Comp& cc = cb.c[n];
		if (set[n]==NULL)
		{
			cb.cls[n] = CM_SKIP;
			continue;
		}
		const CellModel_Set& s = *set[n];
		cb.cls[n] = (uint8_t)s.cls;
		cb.m[n] = (float)s.m;
		cb.vv[n] = s.vv;
		cc.uvv = s.uvv;
		cc.ufo = s.ufo;
		cc.ufn = s.ufn;
		cc.share = s.share;
		cc.nl = s.nl;
		cc.nd = s.nd;
		cc.p0 = p0[n];
		cc.state = (uint16_t)floats;
		floats += StateFloats(s, *poles[n]);
	}
	cb.state = (floats>0) ? CM_STATE : 0;
	if ((cb.cls[0]==CM_LOSSLESS) && (cb.cls[1]==CM_LOSSLESS) && (cb.cls[2]==CM_LOSSLESS))
		cb.state |= CM_LOSSLESS3;
	return floats;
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

void GPU_CellModel::SetFactors(const CellModel& model, int f, int n)
{
	Field& F = field[f];
	const unsigned int nx = numLines[0], ny = numLines[1];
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
			SetFactors(model, f, n);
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
						const CellModel_Set* sets[3];
						const std::vector<CellModel_Pole>* poles[3];
						for (int n=0; n<3; ++n)
						{
							sets[n] = (key.set[n]==UINT32_MAX) ? NULL : &comp[n]->sets[key.set[n]];
							poles[n] = &comp[n]->poles;
						}
						const unsigned int floats = MakeCombo(sets, key.p0, poles, cb);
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

namespace
{
//! what a thread of GPU_CellModel::Direct() found in a field; its ids are its own until they are merged
struct DirectPart
{
	typedef std::array<uint32_t, CellModel::DIRECT_WORDS> SetKey;
	struct SetHash
	{
		size_t operator()(const SetKey& k) const
		{
			uint64_t h = 1469598103934665603ull;
			for (uint32_t w : k)
				h = (h ^ w)*1099511628211ull;
			return (size_t)(h ^ (h>>32));
		}
	};
	struct Set
	{
		CellModel_Set set;
		SetKey key;
		const std::vector<float>* profile;   //!< UPML_PROFILE: m, vv, uvv, ufo, ufn per cell, in profiles
	};
	struct Run {uint32_t start, stop, set;};

	std::unordered_map<SetKey, uint32_t, SetHash> setIds;
	std::map<std::vector<float>, uint32_t> profiles;
	std::vector<Set> sets;
	std::unordered_map<ComboKey, uint32_t, ComboHash> comboIds;
	std::vector<ComboKey> combos;       //!< p0: the start of a run with a profile
	std::vector<uint64_t> first;        //!< per combination the first node with it
	std::vector<uint8_t> hasState;
	size_t count[6] = {0, 0, 0, 0, 0, 0};
	uint64_t numRuns = 0;
	bool valid = true;

	std::vector<uint32_t> keys, before;
	std::vector<float> scratch;
	std::vector<Run> runs[3], merged;
	std::vector<float> values;

	//! the runs of a component on a line, with short UPML runs merged to profiles as in CellModel::BuildLines()
	void LineRuns(const uint32_t* k, size_t nz, std::vector<Run>& out)
	{
		const uint32_t* cls = k + CellModel::DIRECT_CLASS*nz;
		merged.clear();
		for (uint32_t z=0; z<nz; ++z)
		{
			if (cls[z]==CellModel::DIRECT_SKIP)
				continue;
			if ((z>0) && !merged.empty() && (merged.back().stop==z))
			{
				uint32_t diff = 0;
				for (int w=0; w<CellModel::DIRECT_WORDS; ++w)
					diff |= k[w*nz + z] ^ k[w*nz + z-1];
				if (diff==0)
				{
					++merged.back().stop;
					continue;
				}
			}
			merged.push_back(Run{z, z+1, 0});
		}
		out.clear();
		for (size_t i=0; i<merged.size(); )
		{
			size_t j = i+1;
			if (cls[merged[i].start]==CellModel_Set::UPML)
				while ((j<merged.size()) && (cls[merged[j].start]==CellModel_Set::UPML) && (merged[j].start==merged[j-1].stop))
					++j;
			const uint32_t start = merged[i].start, len = merged[j-1].stop - start;
			if ((j-i<2) || (len >= 4*(j-i)))
			{
				for (; i<j; ++i)
				{
					SetKey key;
					for (int w=0; w<CellModel::DIRECT_WORDS; ++w)
						key[w] = k[w*nz + merged[i].start];
					auto it = setIds.find(key);
					if (it==setIds.end())
					{
						it = setIds.emplace(key, (uint32_t)sets.size()).first;
						sets.push_back(Set{CellModel::DirectSet(key.data(), 1), key, NULL});
					}
					out.push_back(Run{merged[i].start, merged[i].stop, it->second});
				}
				continue;
			}
			values.resize(5*(size_t)len);
			for (uint32_t c=0; c<len; ++c)
			{
				const CellModel_Set s = CellModel::DirectSet(k + start + c, nz);
				values[0*len+c] = (float)s.m;
				values[1*len+c] = s.vv;
				values[2*len+c] = s.uvv;
				values[3*len+c] = s.ufo;
				values[4*len+c] = s.ufn;
			}
			auto it = profiles.find(values);
			if (it==profiles.end())
			{
				it = profiles.emplace(values, (uint32_t)sets.size()).first;
				Set s = {CellModel_Set(), SetKey(), &it->first};
				s.set.cls = CellModel_Set::UPML_PROFILE;
				s.set.m = 1;   // the profile has m
				sets.push_back(s);
			}
			out.push_back(Run{start, start+len, it->second});
			i = j;
		}
	}

	//! the combinations of a line from its runs into \a dst; returns its nodes with state
	uint32_t LineCombos(uint64_t node, uint32_t nz, uint32_t* dst)
	{
		uint32_t state = 0;
		size_t r[3] = {0, 0, 0};
		for (uint32_t z=0; z<nz; )
		{
			ComboKey key;
			uint32_t z1 = nz;
			bool st = false;
			for (int n=0; n<3; ++n)
			{
				while ((r[n]<runs[n].size()) && (runs[n][r[n]].stop<=z))
					++r[n];
				key.set[n] = UINT32_MAX;
				key.p0[n] = 0;
				if (r[n]==runs[n].size())
					continue;
				const Run& run = runs[n][r[n]];
				if (run.start>z)
				{
					z1 = std::min(z1, run.start);
					continue;
				}
				z1 = std::min(z1, run.stop);
				key.set[n] = run.set;
				const CellModel_Set::Class cls = sets[run.set].set.cls;
				if (cls==CellModel_Set::UPML_PROFILE)
					key.p0[n] = (int32_t)run.start;
				st = st || (cls==CellModel_Set::UPML_PROFILE) || (cls==CellModel_Set::UPML);
			}
			auto it = comboIds.find(key);
			if (it==comboIds.end())
			{
				it = comboIds.emplace(key, (uint32_t)combos.size()).first;
				combos.push_back(key);
				first.push_back(node + z);
				hasState.push_back(st);
			}
			first[it->second] = std::min(first[it->second], node + z);
			std::fill(dst + z, dst + z1, it->second);
			if (st)
				state += z1 - z;
			z = z1;
		}
		return state;
	}
};
}

std::unique_ptr<GPU_CellModel> GPU_CellModel::Direct(const CellModel& model, const unsigned int lines[3])
{
	std::unique_ptr<GPU_CellModel> result(new GPU_CellModel());
	GPU_CellModel& R = *result;
	for (int a=0; a<3; ++a)
		R.numLines[a] = lines[a];
	const unsigned int nx = lines[0], ny = lines[1], nz = lines[2];
	const size_t totalLines = (size_t)nx*ny, nodes = totalLines*nz;
	// tiles of a few lines along x, which the UPML coefficients of the operator are contiguous along
	static constexpr unsigned int TX = 8, TY = 64;
	const unsigned int tx = (nx+TX-1)/TX, ty = (ny+TY-1)/TY;
	const size_t tiles = (size_t)tx*ty;
	const unsigned int numThreads = (unsigned int)std::min<size_t>(AvailableThreads(), tiles);
	const size_t lineWords = (size_t)3*CellModel::DIRECT_WORDS*nz;
	std::vector<uint8_t> zeroVolt(nodes, 0);
	size_t count[6] = {0, 0, 0, 0, 0, 0};
	uint64_t numRuns = 0;
	size_t numSets = 0;

	for (int f=0; f<2; ++f)
	{
		Field& F = R.field[f];
		for (int n=0; n<3; ++n)
			R.SetFactors(model, f, n);
		F.index.resize(nodes);
		std::vector<DirectPart> parts(numThreads);
		std::vector<uint32_t> owner(tiles), lineState(totalLines);
		ParallelForEach(tiles, numThreads, [&](unsigned int t, size_t tile) {
			DirectPart& P = parts[t];
			owner[tile] = t;
			const unsigned int x0 = (unsigned int)(tile/ty)*TX, x1 = std::min(nx, x0+TX);
			const unsigned int y0 = (unsigned int)(tile%ty)*TY, y1 = std::min(ny, y0+TY);
			P.keys.resize(TX*lineWords);
			P.before.resize(TX*lineWords);
			uint32_t runsBefore[TX] = {};
			for (unsigned int y=y0; y<y1; ++y)
			{
				P.keys.swap(P.before);
				P.valid = model.GetDirectKeys(f, x0, x1, y, P.keys.data(), zeroVolt, P.scratch, P.count) && P.valid;
				for (unsigned int x=x0; x<x1; ++x)
				{
					const size_t line = (size_t)x*ny + y;
					uint32_t* dst = F.index.data() + line*nz;
					const uint32_t* k = P.keys.data() + (x-x0)*lineWords;
					// most lines are those of the line before
					if ((y>y0) && (std::memcmp(k, P.before.data() + (x-x0)*lineWords, lineWords*sizeof(uint32_t))==0))
					{
						std::memcpy(dst, dst-nz, nz*sizeof(uint32_t));
						lineState[line] = lineState[line-1];
					}
					else
					{
						for (int n=0; n<3; ++n)
							P.LineRuns(k + (size_t)n*CellModel::DIRECT_WORDS*nz, nz, P.runs[n]);
						lineState[line] = P.LineCombos((uint64_t)line*nz, nz, dst);
						runsBefore[x-x0] = (uint32_t)(P.runs[0].size() + P.runs[1].size() + P.runs[2].size());
					}
					P.numRuns += runsBefore[x-x0];
				}
			}
		});

		// the combinations of all threads by their first node: the order of the constructor, whatever thread had which tile
		std::vector< std::tuple<uint64_t, uint32_t, uint32_t> > order;   // first node, thread, id
		for (unsigned int t=0; t<numThreads; ++t)
		{
			if (!parts[t].valid)
				return nullptr;
			numRuns += parts[t].numRuns;
			for (int c=0; c<6; ++c)
				count[c] += parts[t].count[c];
			for (size_t k=0; k<parts[t].combos.size(); ++k)
				order.emplace_back(parts[t].first[k], t, (uint32_t)k);
		}
		std::sort(order.begin(), order.end());
		std::vector< std::vector<uint32_t> > remap(numThreads);
		for (unsigned int t=0; t<numThreads; ++t)
			remap[t].resize(parts[t].combos.size());
		std::map<DirectPart::SetKey, uint32_t> setIds[3];
		std::map<std::vector<float>, std::pair<uint32_t, uint32_t> > profiles[3];   // the set, the offset
		uint32_t sets[3] = {0, 0, 0};
		std::unordered_map<ComboKey, uint32_t, ComboHash> ids;
		const std::vector<CellModel_Pole> noPoles;
		const std::vector<CellModel_Pole>* const poles[3] = {&noPoles, &noPoles, &noPoles};
		for (const auto& o : order)
		{
			const DirectPart& P = parts[std::get<1>(o)];
			ComboKey key = P.combos[std::get<2>(o)];
			const CellModel_Set* set[3] = {NULL, NULL, NULL};
			for (int n=0; n<3; ++n)
			{
				if (key.set[n]==UINT32_MAX)
					continue;
				const DirectPart::Set& s = P.sets[key.set[n]];
				set[n] = &s.set;
				if (s.profile==NULL)
				{
					auto it = setIds[n].emplace(s.key, sets[n]);
					sets[n] += it.second;
					key.set[n] = it.first->second;
					continue;
				}
				auto it = profiles[n].find(*s.profile);
				if (it==profiles[n].end())
				{
					const size_t len = s.profile->size()/5;
					if (F.profile[0].size()+len > INT32_MAX)
						throw std::length_error("GPU_CellModel: more than 2^31 cells of UPML profiles in a field");
					it = profiles[n].emplace(*s.profile, std::make_pair(sets[n]++, (uint32_t)F.profile[0].size())).first;
					for (int q=0; q<5; ++q)
						F.profile[q].insert(F.profile[q].end(), s.profile->begin()+q*len, s.profile->begin()+(q+1)*len);
				}
				key.set[n] = it->second.first;
				key.p0[n] = (int32_t)it->second.second - key.p0[n];
			}
			auto it = ids.find(key);
			if (it==ids.end())
			{
				CM_Combo cb;
				F.slotFloats = std::max(F.slotFloats, MakeCombo(set, key.p0, poles, cb));
				it = ids.emplace(key, (uint32_t)F.combos.size()).first;
				F.combos.push_back(cb);
			}
			remap[std::get<1>(o)][std::get<2>(o)] = it->second;
		}
		for (int n=0; n<3; ++n)
			numSets += sets[n];

		// the state slots count up in the order of the nodes
		std::vector<uint64_t> slotBase(totalLines);
		for (size_t line=0; line<totalLines; ++line)
		{
			slotBase[line] = F.numSlots;
			F.numSlots += lineState[line];
		}
		if (F.numSlots > UINT32_MAX)
			throw std::length_error("GPU_CellModel: more than 2^32-1 nodes with state (UPML, dispersive materials) in a field");
		if (F.numSlots > 0)
			F.slot.resize(nodes);
		ParallelForEach(tiles, numThreads, [&](unsigned int, size_t tile) {
			const std::vector<uint32_t>& map = remap[owner[tile]];
			const std::vector<uint8_t>& hasState = parts[owner[tile]].hasState;
			const unsigned int x0 = (unsigned int)(tile/ty)*TX, x1 = std::min(nx, x0+TX);
			const unsigned int y0 = (unsigned int)(tile%ty)*TY, y1 = std::min(ny, y0+TY);
			for (unsigned int x=x0; x<x1; ++x)
				for (unsigned int y=y0; y<y1; ++y)
				{
					const size_t line = (size_t)x*ny + y;
					uint32_t* idx = F.index.data() + line*nz;
					if (F.numSlots>0)
					{
						uint32_t* slot = F.slot.data() + line*nz;
						uint32_t next = (uint32_t)slotBase[line];
						if (lineState[line]==0)
							std::fill(slot, slot + nz, UINT32_MAX);
						else
							for (unsigned int z=0; z<nz; ++z)
								slot[z] = hasState[idx[z]] ? next++ : UINT32_MAX;
					}
					for (unsigned int z=0; z<nz; ++z)
						idx[z] = map[idx[z]];
				}
		});
	}

	if (g_settings.GetVerboseLevel()>0)
		std::cout << "GPU_CellModel: built without the runs of the cell model; counts: runs " << numRuns << ", sets in use " << numSets
		          << ", zero " << count[0] << ", lossless " << count[1] << ", lossy " << count[2] << ", upml " << count[3]
		          << ", dispersive " << count[4] << ", inert " << count[5] << std::endl;
	return result;
}

std::string GPU_CellModel::Difference(const GPU_CellModel& o) const
{
	const size_t nz = numLines[2];
	for (int f=0; f<2; ++f)
	{
		const Field &A = field[f], &B = o.field[f];
		const std::string name = f ? "currents: " : "voltages: ";
		if ((A.numSlots!=B.numSlots) || (A.slotFloats!=B.slotFloats) || (A.slot!=B.slot))
			return name + "the state slots";
		if (A.index!=B.index)
			return name + "the node index";
		if ((A.combos.size()!=B.combos.size()) || (A.poles.size()!=B.poles.size()) || (A.profile[0].size()!=B.profile[0].size()))
			return name + "the number of combinations, poles or profile cells";
		for (int n=0; n<3; ++n)
			if ((A.gx[n]!=B.gx[n]) || (A.gy[n]!=B.gy[n]) || (A.gxy[n]!=B.gxy[n]) || (A.gz[n]!=B.gz[n]))
				return name + "the mesh factors";
		for (size_t c=0; c<A.combos.size(); ++c)
		{
			const CM_Combo &a = A.combos[c], &b = B.combos[c];
			bool same = (a.state==b.state);
			for (int n=0; n<3; ++n)
			{
				const CM_Comp &p = a.c[n], &q = b.c[n];
				same = same && (a.cls[n]==b.cls[n]) && (a.m[n]==b.m[n]) && (a.vv[n]==b.vv[n]) && (p.uvv==q.uvv) && (p.ufo==q.ufo)
				       && (p.ufn==q.ufn) && (p.share==q.share) && (p.state==q.state) && (p.nl==q.nl) && (p.nd==q.nd)
				       && ((a.cls[n]==CM_UPML_PROFILE) || (p.p0==q.p0));
			}
			if (!same)
				return name + "combination " + std::to_string(c);
		}
		for (size_t i=0; i<A.index.size(); ++i)
			for (int n=0; n<3; ++n)
				if (A.combos[A.index[i]].cls[n]==CM_UPML_PROFILE)
				{
					const int64_t z = (int64_t)(i%nz);
					for (int q=0; q<5; ++q)
						if (A.profile[q][A.combos[A.index[i]].c[n].p0 + z]!=B.profile[q][B.combos[B.index[i]].c[n].p0 + z])
							return name + "the UPML profile of node " + std::to_string(i);
				}
	}
	return "";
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
