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

#include "cell_model.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <tuple>
#include <typeinfo>
#include <array>
#include <set>
#include <atomic>

#include "tools/global.h"
#include "tools/useful.h"
#include "operator.h"
#include "tools/hdf5_file_writer.h"
#include "tools/arraylib/array_nijk.h"
#include "extensions/operator_ext_upml.h"
#include "extensions/operator_ext_cylinder.h"
#include "extensions/engine_ext_upml.h"
#include "extensions/engine_ext_lorentzmaterial.h"
#include "extensions/engine_ext_debyematerial.h"
#include "extensions/operator_ext_lorentzmaterial.h"
#include "extensions/operator_ext_debyematerial.h"
#include "extensions/operator_ext_excitation.h"
#include "extensions/operator_ext_mur_abc.h"
#include "extensions/operator_ext_lumpedRLC.h"
#include "extensions/operator_ext_steadystate.h"

using std::cout;
using std::endl;

// cells whose material part m agrees in the upper 20 bits of the mantissa (2^-20, about
// 1e-6 relative) share a run: the double rounded to them, as an integer
static const int M_DROP_BITS = 32;

static inline int64_t QuantiseM(double m)
{
	uint64_t b;
	std::memcpy(&b, &m, sizeof(b));
	return (int64_t)((b + (1ull<<(M_DROP_BITS-1))) >> M_DROP_BITS);
}

static inline double DequantiseM(int64_t q)
{
	const uint64_t b = (uint64_t)q << M_DROP_BITS;
	double m;
	std::memcpy(&m, &b, sizeof(m));
	return m;
}

// a float rounded to the upper 20 bits of its mantissa
static inline float RoundMantissa(float x)
{
	uint32_t b;
	std::memcpy(&b, &x, sizeof(b));
	b = (b + 4u) & ~7u;
	std::memcpy(&x, &b, sizeof(x));
	return x;
}

void CellModel_NodeSet::Init(size_t nodes)
{
	bits.assign((nodes+63)/64, 0);
	before.clear();
}

bool CellModel_NodeSet::Add(size_t lin)
{
	const uint64_t bit = 1ull<<(lin&63);
	if (bits[lin>>6] & bit)
		return false;
	bits[lin>>6] |= bit;
	return true;
}

void CellModel_NodeSet::Finish()
{
	before.resize(bits.size());
	uint64_t count = 0;
	for (size_t w=0; w<bits.size(); ++w)
	{
		before[w] = count;
		count += std::bitset<64>(bits[w]).count();
	}
}

int64_t CellModel_NodeSet::Find(size_t lin) const
{
	const uint64_t w = bits[lin>>6];
	const unsigned int b = lin & 63;
	if (((w>>b) & 1)==0)
		return -1;
	return before[lin>>6] + std::bitset<64>(w & ((1ull<<b)-1)).count();
}

CellModel::CellModel(const Operator* op) : Op(op), m_SkipInert(false)
{
	for (int n=0; n<3; ++n)
		numLines[n] = op->GetNumberOfLines(n, true);
}

void CellModel::Analyse(bool skipInert)
{
	m_SkipInert = skipInert;
	m_UPML.clear();
	m_Fused.clear();
	for (size_t n=0; n<Op->GetNumberOfExtentions(); ++n)
	{
		const Operator_Ext_UPML* upml = dynamic_cast<const Operator_Ext_UPML*>(Op->GetExtension(n));
		if (upml==NULL)
			continue;
		// FreeFused() frees the coefficients: an operator serves one engine (as its own, Operator::CreateEngine())
		if (upml->vv.data()==NULL)
			throw std::logic_error("CellModel: the UPML coefficients are freed, by an engine created on this operator before");
		m_UPML.push_back(upml);
		upml->m_Fused = true;
		m_Fused.push_back(upml);
	}
	// the UPML regions per axis and line, for FindUPML()
	for (int a=0; a<3; ++a)
		m_UPMLMask[a].clear();
	if (!m_UPML.empty() && (m_UPML.size()<=64))
		for (int a=0; a<3; ++a)
		{
			m_UPMLMask[a].assign(numLines[a], 0);
			for (size_t u=0; u<m_UPML.size(); ++u)
				for (unsigned int l=0; l<m_UPML[u]->m_numLines[a]; ++l)
					if (m_UPML[u]->m_StartPos[a]+l<numLines[a])
						m_UPMLMask[a][m_UPML[u]->m_StartPos[a]+l] |= (uint64_t)1<<u;
		}
	FindDispersive();
	for (const Dispersive& d : m_Disp)
		m_Fused.push_back(d.op);
	FindInert();
	CalcGeometry();
}

bool CellModel::IsFused(const Operator_Extension* ext) const
{
	return std::find(m_Fused.begin(), m_Fused.end(), ext)!=m_Fused.end();
}

void CellModel::DropFused(std::vector<Engine_Extension*>& exts) const
{
	// the engine updates their cells itself (the classes UPML, UPML_PROFILE, DISP)
	std::vector<Engine_Extension*> keep;
	for (size_t n=0; n<exts.size(); ++n)
	{
		Engine_Extension* e = exts[n];
		if (!IsFused(e->GetOperatorExtension()))
		{
			keep.push_back(e);
			continue;
		}
		const std::type_info& type = typeid(*e);
		if ((type!=typeid(Engine_Ext_UPML)) && (type!=typeid(Engine_Ext_LorentzMaterial)) && (type!=typeid(Engine_Ext_DebyeMaterial)))
			throw std::logic_error("CellModel: an unknown engine extension of the fused " + e->GetExtensionName());
		delete e;
	}
	exts = keep;
}

void CellModel::FreeFused()
{
	FreeDispersive();
	// the UPML cells hold their coefficients now: free the extension's (24 bytes per node of a component pair)
	for (const Operator_Ext_UPML* upml : m_UPML)
	{
		Operator_Ext_UPML* w = const_cast<Operator_Ext_UPML*>(upml);
		w->FreeCoeffs();
	}
	// the analysis: the cell sets of the dispersive extensions, the excited voltages
	m_Disp.clear();
	m_ExcitedVolt.clear();
}

void CellModel::FindDispersive()
{
	m_Disp.clear();
	m_NotFused.clear();
	bool cylinder = false;
	for (size_t n=0; n<Op->GetNumberOfExtentions(); ++n)
		if (dynamic_cast<const Operator_Ext_Cylinder*>(Op->GetExtension(n)))
			cylinder = true;
	const size_t N1 = numLines[1], N2 = numLines[2];
	const size_t nodes = (size_t)numLines[0]*N1*N2;
	int poles[2] = {0, 0};   // the Drude/Lorentz and the Debye poles a cell may have
	for (size_t n=0; n<Op->GetNumberOfExtentions(); ++n)
	{
		Dispersive d;
		d.op = dynamic_cast<const Operator_Ext_Dispersive*>(Op->GetExtension(n));
		d.lorentz = dynamic_cast<const Operator_Ext_LorentzMaterial*>(Op->GetExtension(n));
		d.debye = dynamic_cast<const Operator_Ext_DebyeMaterial*>(Op->GetExtension(n));
		if ((d.lorentz==NULL) && (d.debye==NULL))
			continue;
		const int kind = d.lorentz ? 0 : 1;
		const int np = d.lorentz ? d.lorentz->m_Order : d.debye->m_PoleCount;
		std::string why;
		if (cylinder)
			why = "the cylinder extension (a closed alpha axis or r=0)";
		else if (poles[0]+poles[1]+np>MAX_POLES)
			why = "more than " + std::to_string(MAX_POLES) + " poles in total";
		else if (d.debye && (poles[1]>0))
			why = "a second Debye extension";
		for (int o=0; (o<d.op->m_Order) && why.empty(); ++o)
			if ((d.op->m_LM_Count[o]>0) && (d.op->m_LM_pos[o][0]==NULL))
				why = "its cells freed by an engine before";
		d.cells.resize(d.op->m_Order);
		for (int o=0; (o<d.op->m_Order) && why.empty(); ++o)
		{
			CellModel_NodeSet& set = d.cells[o];
			set.Init(nodes);
			unsigned int* const* pos = d.op->m_LM_pos[o];
			for (size_t i=0; (i<d.op->m_LM_Count[o]) && why.empty(); ++i)
			{
				const unsigned int p[3] = {pos[0][i], pos[1][i], pos[2][i]};
				const size_t lin = (p[0]*N1 + p[1])*N2 + p[2];
				unsigned int loc[3];
				// the rank of a cell is its index in the list only if the list ascends
				if ((i>0) && (lin < (((size_t)pos[0][i-1]*N1 + pos[1][i-1])*N2 + pos[2][i-1])))
					why = "its cells out of order";
				else if (!set.Add(lin))
					why = "a cell twice";
				else if (FindUPML(p, loc))
					why = "a dispersive cell in a UPML";
			}
			set.Finish();
		}
		if (why.empty())
		{
			poles[kind] += np;
			m_Disp.push_back(d);
		}
		else
		{
			m_NotFused.push_back(d.op->GetExtensionName() + ": " + why);
			if (g_settings.GetVerboseLevel()>0)
				cout << "CellModel: the " << d.op->GetExtensionName() << " stays an extension: " << why << endl;
		}
	}
}

void CellModel::FindInert()
{
	m_ExcitedVolt.clear();
	for (size_t n=0; n<Op->GetNumberOfExtentions() && m_SkipInert; ++n)
	{
		const Operator_Extension* e = Op->GetExtension(n);
		if (const Operator_Ext_Excitation* exc = dynamic_cast<const Operator_Ext_Excitation*>(e))
		{
			for (size_t i=0; i<exc->Volt_Count; ++i)
			{
				const size_t lin = ((size_t)exc->Volt_index[0][i]*numLines[1] + exc->Volt_index[1][i])*numLines[2] + exc->Volt_index[2][i];
				m_ExcitedVolt.insert(3*lin + exc->Volt_dir[i]);
			}
			continue;
		}
		// extensions that write voltages only where the coefficients are not zero, or on the outer lines
		const bool known = dynamic_cast<const Operator_Ext_UPML*>(e) || dynamic_cast<const Operator_Ext_Mur_ABC*>(e)
		                || dynamic_cast<const Operator_Ext_LumpedRLC*>(e) || dynamic_cast<const Operator_Ext_SteadyState*>(e)
		                || dynamic_cast<const Operator_Ext_LorentzMaterial*>(e) || dynamic_cast<const Operator_Ext_DebyeMaterial*>(e);
		if (!known)
			m_SkipInert = false;
	}
}

bool CellModel::IsZeroVolt(int n, const unsigned int pos[3]) const
{
	for (int a=0; a<3; ++a)
		if ((pos[a]==0) || (pos[a]+1>=numLines[a]))
			return false;
	unsigned int loc[3];
	FDTD_FLOAT vv, vi;
	Op->GetCoeffPair(0, n, pos, vv, vi);
	if ((vv!=0) || (vi!=0) || FindUPML(pos, loc))
		return false;
	const size_t lin = ((size_t)pos[0]*numLines[1] + pos[1])*numLines[2] + pos[2];
	return m_ExcitedVolt.count(3*lin + n)==0;
}

bool CellModel::IsInertCurr(int n, const unsigned int pos[3]) const
{
	// I_n += iv * (V_nPP(pos) - V_nPP(pos+e_nP) - V_nP(pos) + V_nP(pos+e_nPP))
	const int nP = (n+1)%3, nPP = (n+2)%3;
	unsigned int q[3] = {pos[0], pos[1], pos[2]};
	if (!IsZeroVolt(nPP, q) || !IsZeroVolt(nP, q))
		return false;
	++q[nP];
	if (!IsZeroVolt(nPP, q))
		return false;
	--q[nP];
	++q[nPP];
	return IsZeroVolt(nP, q);
}

void CellModel::FreeDispersive()
{
	// the sets and the pole states hold it all now: up to 6 floats per cell, pole and component, and the
	// cell list; the counts and the flags stay (ShowStat()), the destructors take NULL
	auto free3 = [](FDTD_FLOAT** a) {
		if (a)
			for (int n=0; n<3; ++n)
			{
				delete[] a[n];
				a[n] = NULL;
			}
	};
	for (const Dispersive& d : m_Disp)
	{
		Operator_Ext_Dispersive* op = const_cast<Operator_Ext_Dispersive*>(d.op);
		for (int o=0; o<op->m_Order; ++o)
			for (int n=0; n<3; ++n)
			{
				delete[] op->m_LM_pos[o][n];
				op->m_LM_pos[o][n] = NULL;
			}
		if (d.lorentz)
		{
			Operator_Ext_LorentzMaterial* L = const_cast<Operator_Ext_LorentzMaterial*>(d.lorentz);
			for (int o=0; o<L->m_Order; ++o)
			{
				if (L->m_volt_ADE_On[o])
				{
					free3(L->v_int_ADE[o]);
					free3(L->v_ext_ADE[o]);
				}
				if (L->m_curr_ADE_On[o])
				{
					free3(L->i_int_ADE[o]);
					free3(L->i_ext_ADE[o]);
				}
				if (L->m_volt_Lor_ADE_On[o])
					free3(L->v_Lor_ADE[o]);
				if (L->m_curr_Lor_ADE_On[o])
					free3(L->i_Lor_ADE[o]);
			}
		}
		if (d.debye)
		{
			Operator_Ext_DebyeMaterial* D = const_cast<Operator_Ext_DebyeMaterial*>(d.debye);
			for (int o=0; o<D->m_PoleCount; ++o)
			{
				if (D->v_relax_ADE)
					free3(D->v_relax_ADE[o]);
				if (D->v_drive_ADE)
					free3(D->v_drive_ADE[o]);
			}
			free3(D->v_share_ADE);
		}
	}
}

void CellModel::GetCellPoles(int f, int n, const unsigned int pos[3], CellKey& key) const
{
	const size_t lin = ((size_t)pos[0]*numLines[1] + pos[1])*numLines[2] + pos[2];
	// the Drude/Lorentz poles first, in the order of their extensions and orders: their apply passes subtract in it
	for (const Dispersive& d : m_Disp)
	{
		const Operator_Ext_LorentzMaterial* L = d.lorentz;
		if (L==NULL)
			continue;
		for (int o=0; o<L->m_Order; ++o)
		{
			if (!((f==0) ? L->m_volt_ADE_On[o] : L->m_curr_ADE_On[o]))
				continue;
			const int64_t i = d.cells[o].Find(lin);
			if (i<0)
				continue;
			const float ext = (f==0) ? L->v_ext_ADE[o][n][i] : L->i_ext_ADE[o][n][i];
			if (ext==0)
				continue;   // a component without the material: its J stays 0
			const bool lorentz = (f==0) ? L->m_volt_Lor_ADE_On[o] : L->m_curr_Lor_ADE_On[o];
			CellModel_Pole& p = key.poles[key.nl++];
			p.k_int = (f==0) ? L->v_int_ADE[o][n][i] : L->i_int_ADE[o][n][i];
			p.k_ext = RoundMantissa(ext);
			p.k_lor = lorentz ? RoundMantissa((f==0) ? L->v_Lor_ADE[o][n][i] : L->i_Lor_ADE[o][n][i]) : 0;
		}
	}
	// then the Debye poles (voltages only), of at most one extension (FindDispersive())
	for (const Dispersive& d : m_Disp)
	{
		const Operator_Ext_DebyeMaterial* D = d.debye;
		if ((D==NULL) || (f!=0) || !D->m_volt_ADE_On[0])
			continue;
		const int64_t i = d.cells[0].Find(lin);
		if (i<0)
			continue;
		double S = 0;
		for (int o=0; o<D->m_PoleCount; ++o)
		{
			const float drive = D->v_drive_ADE[o][n][i];
			if (drive==0)
				continue;   // a component without the material: its W stays 0
			CellModel_Pole& p = key.poles[key.nl + key.nd++];
			p.k_int = D->v_relax_ADE[o][n][i];
			p.k_ext = RoundMantissa(drive);
			p.k_lor = 0;
			S += p.k_ext;
		}
		// v_share_ADE of the rounded drives: (1 + S)(1 - share) = 1 as far as a float holds it
		if (key.nd>0)
			key.share = (float)(S/(1.0 + S));
	}
}

const Operator_Ext_UPML* CellModel::FindUPML(const unsigned int pos[3], unsigned int loc[3]) const
{
	if (m_UPML.empty())
		return NULL;
	if (!m_UPMLMask[0].empty())
	{
		// the first region that covers pos, as the search below
		const uint64_t m = m_UPMLMask[0][pos[0]] & m_UPMLMask[1][pos[1]] & m_UPMLMask[2][pos[2]];
		if (m==0)
			return NULL;
		unsigned int n = 0;
		while (!((m>>n) & 1))
			++n;
		const Operator_Ext_UPML* upml = m_UPML[n];
		for (int a=0; a<3; ++a)
			loc[a] = pos[a] - upml->m_StartPos[a];
		return upml;
	}
	for (const Operator_Ext_UPML* upml : m_UPML)
	{
		bool inside = true;
		for (int a=0; a<3 && inside; ++a)
			inside = (pos[a]>=upml->m_StartPos[a]) && (pos[a]<upml->m_StartPos[a]+upml->m_numLines[a]);
		if (!inside)
			continue;
		for (int a=0; a<3; ++a)
			loc[a] = pos[a] - upml->m_StartPos[a];
		return upml;
	}
	return NULL;
}

// The factors g = L/A of a cell, per axis: for a voltage the primary edge
// length along n over the dual area across it, for a current the dual edge
// length over the primary area. Any factorisation is exact (m = vi/g takes
// the rest); this one makes m depend on the material only, on a Cartesian mesh.
void CellModel::CalcGeometry()
{
	for (int a=0; a<3; ++a)
	{
		const unsigned int N = numLines[a];
		std::vector<double> prim(N), dual(N);
		for (unsigned int i=0; i+1<N; ++i)
			prim[i] = Op->GetDiscLine(a, i+1) - Op->GetDiscLine(a, i);
		prim[N-1] = N>1 ? prim[N-2] : 1;
		for (unsigned int i=0; i<N; ++i)
		{
			double lo = (i>0) ? prim[i-1] : prim[0];
			double hi = (i+1<N) ? prim[i] : prim[N-1];
			dual[i] = 0.5*(lo + hi);
		}
		for (int n=0; n<3; ++n)
		{
			std::vector<double>& gv = m_G[0][n][a];
			std::vector<double>& gi = m_G[1][n][a];
			gv.resize(N);
			gi.resize(N);
			for (unsigned int i=0; i<N; ++i)
			{
				gv[i] = (a==n) ? prim[i] : 1.0/dual[i];
				gi[i] = (a==n) ? dual[i] : 1.0/prim[i];
			}
		}
	}
}

double CellModel::CellKey::M() const
{
	if (cls==CellModel_Set::ZERO || sign==0)
		return 0;
	return sign*DequantiseM(q);
}

uint32_t CellModel::CellKey::Hash() const
{
	// FNV-1a over the fields; a collision only merges two runs in the statistics
	uint32_t h = 2166136261u;
	auto mix = [&h](const void* p, size_t n) {
		for (size_t i=0; i<n; ++i)
			h = (h ^ ((const unsigned char*)p)[i]) * 16777619u;
	};
	mix(&cls, sizeof(cls));
	mix(&vv, sizeof(vv));
	mix(&q, sizeof(q));
	mix(&sign, sizeof(sign));
	mix(&uvv, sizeof(uvv));
	mix(&ufo, sizeof(ufo));
	mix(&ufn, sizeof(ufn));
	mix(&nl, sizeof(nl));
	mix(&nd, sizeof(nd));
	mix(&share, sizeof(share));
	mix(poles, NumPoles()*sizeof(CellModel_Pole));
	return h;
}

CellModel::CellKey CellModel::GetCellKey(int f, int n, const unsigned int pos[3]) const
{
	CellKey key;
	FDTD_FLOAT s, c;
	Op->GetCoeffPair(f, n, pos, s, c);
	key.vv = s;
	key.q = 0;
	key.sign = 0;
	key.uvv = key.ufo = key.ufn = 0;
	key.nl = key.nd = 0;
	key.share = 0;
	std::memset(key.poles, 0, sizeof(key.poles));
	unsigned int loc[3];
	const Operator_Ext_UPML* upml = FindUPML(pos, loc);
	if (upml)
	{
		// the main coefficients (rewritten by the UPML for its flux) and the UPML ones, graded with the depth
		Operator_Ext_UPML* w = const_cast<Operator_Ext_UPML*>(upml);   // its Get*() are not const
		key.cls = CellModel_Set::UPML;
		key.uvv = (f==0) ? w->GetVV(n, loc)   : w->GetII(n, loc);
		key.ufo = (f==0) ? w->GetVVFO(n, loc) : w->GetIIFO(n, loc);
		key.ufn = (f==0) ? w->GetVVFN(n, loc) : w->GetIIFN(n, loc);
	}
	else if ((s==0) && (c==0))
	{
		key.cls = CellModel_Set::ZERO;
		return key;
	}
	else
	{
		key.cls = (s==1.0f) ? CellModel_Set::LOSSLESS : CellModel_Set::LOSSY;
		if (!m_Disp.empty())
			GetCellPoles(f, n, pos, key);
		if (key.NumPoles()>0)
			key.cls = CellModel_Set::DISP;
	}
	const double g = m_G[f][n][0][pos[0]] * m_G[f][n][1][pos[1]] * m_G[f][n][2][pos[2]];
	const double m = c/g;
	if (m!=0)
	{
		key.sign = (m>0) ? 1 : -1;
		key.q = QuantiseM(std::fabs(m));
	}
	return key;
}

// where the keys \a k and \a o of \a count nodes (GetDirectKeys(): the words of a node \a stride apart) differ, into \a diff; returns how many
static uint32_t KeyChanges(const uint32_t* k, const uint32_t* o, size_t count, size_t stride, uint32_t* diff)
{
	std::memset(diff, 0, count*sizeof(uint32_t));
	for (int w=0; w<CellModel::DIRECT_WORDS; ++w, k+=stride, o+=stride)
		for (size_t i=0; i<count; ++i)
			diff[i] |= k[i] ^ o[i];
	uint32_t changes = 0;
	for (size_t i=0; i<count; ++i)
		changes += (diff[i]!=0);
	return changes;
}

int CellModel::RecommendFastAxis() const
{
	// the runs along each axis, over all components of both fields, counted on planes: along y and z on planes
	// normal to x, along x and z on planes normal to y, every line walked along z, the operator's order in memory.
	// A large model is sampled, one plane in 16 per axis (at least 32), at a random position within its 16 so that
	// a periodic structure does not line up with the sample; a run starts at the first line or where the key changes
	const unsigned int N[3] = {numLines[0], numLines[1], numLines[2]};
	unsigned int K[2];
	std::vector< std::pair<int, unsigned int> > planes;   // (normal, line)
	for (int a=0; a<2; ++a)
	{
		K[a] = std::min(N[a], std::max(32u, (N[a]+15)/16));
		uint32_t r = 2463534242u + a;   // the same planes in every run
		for (unsigned int k=0; k<K[a]; ++k)
		{
			const unsigned int lo = (unsigned int)((uint64_t)N[a]*k/K[a]);
			const unsigned int hi = (unsigned int)((uint64_t)N[a]*(k+1)/K[a]);
			r ^= r<<13;
			r ^= r>>17;
			r ^= r<<5;
			planes.push_back(std::make_pair(a, lo + r%(hi-lo)));
		}
	}
	const unsigned int numThreads = AvailableThreads();
	std::vector<uint64_t> part(6*numThreads, 0);   // per thread runs and cells per axis
	std::vector< std::vector<uint32_t> > last(numThreads, std::vector<uint32_t>(N[2]));
	const bool direct = NoDirectKeys().empty();
	std::atomic<bool> valid(direct);
	if (direct)
		// the same from the keys of whole lines, all three components at once
		ParallelForEach(2*planes.size(), numThreads, [&](unsigned int t, size_t i) {
			const int f = (int)(i%2), a = planes[i/2].first, b = 1-a;
			const unsigned int TX = 8, nz = N[2];
			const size_t words = (size_t)3*DIRECT_WORDS*nz;   // of a line, all components
			const unsigned int block = (b==0) ? TX : 1;
			// the block of lines after the last line of the block before
			std::vector<uint32_t> keys((block+1)*words), diff(nz);
			std::vector<uint8_t> none;
			std::vector<float> scratch;
			size_t count[6] = {0, 0, 0, 0, 0, 0};
			uint64_t runsB = 0, runsZ = 0;
			for (unsigned int l0=0; l0<N[b]; l0+=block)
			{
				const unsigned int l1 = std::min(N[b], l0+block);
				const unsigned int x0 = (b==0) ? l0 : planes[i/2].second, x1 = (b==0) ? l1 : x0+1;
				const unsigned int y = (b==0) ? planes[i/2].second : l0;
				if (!LineKeys(f, x0, x1, y, keys.data()+words, none, scratch, count, true))
				{
					valid = false;
					return;
				}
				for (unsigned int l=l0; l<l1; ++l)
					for (int n=0; n<3; ++n)
					{
						const uint32_t* k = keys.data() + (l-l0+1)*words + (size_t)n*DIRECT_WORDS*nz;
						if (l==0)
							runsB += nz;
						else
							runsB += KeyChanges(k, k-words, nz, nz, diff.data());
						runsZ += 1 + KeyChanges(k+1, k, nz-1, nz, diff.data());
					}
				std::memcpy(keys.data(), keys.data() + (l1-l0)*words, words*sizeof(uint32_t));
			}
			uint64_t* p = &part[6*t];
			p[b] += runsB;
			p[2] += runsZ;
			p[3+b] += (uint64_t)3*N[b]*nz;
			p[5] += (uint64_t)3*N[b]*nz;
		});
	if (!valid)
	{
		std::fill(part.begin(), part.end(), (uint64_t)0);
		ParallelForEach(6*planes.size(), numThreads, [&](unsigned int t, size_t i) {
			const int f = (int)(i%6)/3, n = (int)(i%6)%3;
			const int a = planes[i/6].first, b = 1-a;   // the lines across the plane: along b and z
			uint32_t* prev = last[t].data();   // the keys of the previous line along b
			uint64_t runsB = 0, runsZ = 0;
			unsigned int pos[3];
			pos[a] = planes[i/6].second;
			for (pos[b]=0; pos[b]<N[b]; ++pos[b])
			{
				uint32_t before = 0;
				for (pos[2]=0; pos[2]<N[2]; ++pos[2])
				{
					const uint32_t k = GetCellKey(f, n, pos).Hash();
					runsB += (pos[b]==0) || (k!=prev[pos[2]]);
					runsZ += (pos[2]==0) || (k!=before);
					prev[pos[2]] = before = k;
				}
			}
			uint64_t* p = &part[6*t];
			p[b] += runsB;
			p[2] += runsZ;
			p[3+b] += (uint64_t)N[b]*N[2];
			p[5] += (uint64_t)N[b]*N[2];
		});
	}
	double len[3] = {0, 0, 0};   // the mean run length
	for (int a=0; a<3; ++a)
	{
		uint64_t runs = 0, cells = 0;
		for (size_t t=0; t<numThreads; ++t)
		{
			runs += part[6*t+a];
			cells += part[6*t+3+a];
		}
		len[a] = runs ? (double)cells/runs : 0;
	}

	// the longest runs; within 2 % (the sample's error, no difference in speed) the axis with more lines, else z
	int fast = 2;
	for (int a=0; a<2; ++a)
		if ((len[a]>1.02*len[fast]) || ((len[a]>=len[fast]/1.02) && (N[a]>N[fast])))
			fast = a;
	if (g_settings.GetVerboseLevel()>0)
	{
		cout << "CellModel: mean run length along x, y, z: " << len[0] << ", " << len[1] << ", " << len[2];
		if ((K[0]<N[0]) || (K[1]<N[1]))
			cout << " (on " << K[0] << " of " << N[0] << " planes normal to x, " << K[1] << " of " << N[1] << " normal to y)";
		cout << "; the fewest runs along " << (char)('x'+fast) << endl;
	}
	return fast;
}

void CellModel::BuildLines(int f, int n, int A, int B, uint32_t chunk, unsigned int a0, unsigned int a1, BuildPart& P, LineRuns& where) const
{
	const int F = m_F, S = m_S, M = m_M;
	// the currents are updated on [0, numLines-1) per axis
	const unsigned int last = (f==0) ? 0 : 1;
	unsigned int pos[3];
	for (pos[A]=a0; pos[A]<a1; ++pos[A])
		for (pos[B]=0; pos[B]<numLines[B]; ++pos[B])
		{
			const size_t line = (size_t)pos[S]*numLines[M] + pos[M];
			std::vector<CellModel_Run>& runs = P.runs;
			const size_t first = runs.size();
			where.chunk[line] = chunk;
			where.first[line] = first;
			if ((pos[S]+last>=numLines[S]) || (pos[M]+last>=numLines[M]))
				continue;
			CellKey prev = CellKey();
			bool open = false;   // the last run ends at pos[F]
			for (pos[F]=0; pos[F]+last<numLines[F]; ++pos[F])
			{
				CellKey key = GetCellKey(f, n, pos);
				if ((f==1) && m_SkipInert && (key.cls==CellModel_Set::LOSSLESS) && IsInertCurr(n, pos))
				{
					++P.count[5];   // in no run
					open = false;
					continue;
				}
				++P.count[key.cls];
				if (open && (key==prev))
				{
					++runs.back().stop;
					continue;
				}
				std::vector<float> pk;
				pk.push_back(key.nl);
				pk.push_back(key.share);
				for (int p=0; p<key.NumPoles(); ++p)
				{
					pk.push_back(key.poles[p].k_int);
					pk.push_back(key.poles[p].k_ext);
					pk.push_back(key.poles[p].k_lor);
				}
				const SetKey sk(key.cls, key.vv, key.q, key.sign, key.uvv, key.ufo, key.ufn, pk);
				auto it = P.setIndex.find(sk);
				if (it==P.setIndex.end())
				{
					CellModel_Set set;
					set.cls = key.cls;
					set.m = key.M();
					set.vv = (key.cls==CellModel_Set::LOSSLESS) ? 1.0f : key.vv;
					set.uvv = key.uvv;
					set.ufo = key.ufo;
					set.ufn = key.ufn;
					set.offset = (uint32_t)P.poles.size();
					set.nl = key.nl;
					set.nd = key.nd;
					set.share = key.share;
					P.poles.insert(P.poles.end(), key.poles, key.poles+key.NumPoles());
					it = P.setIndex.insert(std::make_pair(sk, (uint32_t)P.sets.size())).first;
					P.sets.push_back(set);
					P.keys.push_back(sk);
				}
				CellModel_Run run;
				run.start = pos[F];
				run.stop = pos[F]+1;
				run.set = it->second;
				run.u = 0;
				runs.push_back(run);
				prev = key;
				open = true;
			}
			// neighbouring short UPML runs: one run with a profile (a PML normal to the fast axis). Their
			// mean length is ~1 along a PML's normal and long along it, so the threshold barely matters:
			// pml and inhomogeneous M give the same runs for 2, 4 and 8 and speeds within noise; no
			// profiles is 15-20 % slower, profiles for all UPML runs up to 8 % slower (per-cell coefficients)
			std::vector<CellModel_Run> merged;
			for (size_t i=first; i<runs.size(); )
			{
				size_t j = i+1;
				if (P.sets[runs[i].set].cls==CellModel_Set::UPML)
					while ((j<runs.size()) && (P.sets[runs[j].set].cls==CellModel_Set::UPML) && (runs[j].start==runs[j-1].stop))
						++j;
				const unsigned int len = runs[j-1].stop - runs[i].start;
				if ((j-i<2) || (len >= 4*(j-i)))
				{
					merged.insert(merged.end(), runs.begin()+i, runs.begin()+j);
					i = j;
					continue;
				}
				std::vector<float> values(5*len);
				for (size_t q=i; q<j; ++q)
				{
					const CellModel_Set& s = P.sets[runs[q].set];
					for (unsigned int k=runs[q].start; k<runs[q].stop; ++k)
					{
						const unsigned int c = k - runs[i].start;
						values[0*len+c] = (float)s.m;
						values[1*len+c] = s.vv;
						values[2*len+c] = s.uvv;
						values[3*len+c] = s.ufo;
						values[4*len+c] = s.ufn;
					}
				}
				auto pit = P.profileIndex.find(values);
				if (pit==P.profileIndex.end())
				{
					if (P.profile[0].size()+len > 0xffffffffu)
						throw std::length_error("CellModel: more than 2^32 cells of UPML profiles in a component");
					pit = P.profileIndex.insert(std::make_pair(values, (uint32_t)P.profile[0].size())).first;
					for (int q=0; q<5; ++q)
						P.profile[q].insert(P.profile[q].end(), values.begin()+q*len, values.begin()+(q+1)*len);
				}
				const SetKey sk(CellModel_Set::UPML_PROFILE, 0, pit->second, 0, 0, 0, 0, std::vector<float>());
				auto it = P.setIndex.find(sk);
				if (it==P.setIndex.end())
				{
					CellModel_Set set = CellModel_Set();
					set.cls = CellModel_Set::UPML_PROFILE;
					set.m = 1;   // the kernel's a is then the slow factor, the profile has m
					set.offset = pit->second;
					it = P.setIndex.insert(std::make_pair(sk, (uint32_t)P.sets.size())).first;
					P.sets.push_back(set);
					P.keys.push_back(sk);
				}
				CellModel_Run run;
				run.start = runs[i].start;
				run.stop = runs[j-1].stop;
				run.set = it->second;
				run.u = 0;
				merged.push_back(run);
				i = j;
			}
			runs.resize(first);
			runs.insert(runs.end(), merged.begin(), merged.end());
			where.count[line] = (uint32_t)(runs.size() - first);
		}
}

void CellModel::MergeParts(int f, int n, std::vector<BuildPart>& parts, const LineRuns& where, size_t count[6])
{
	CellModel_Component& r = m_Comp[f][n];
	const size_t nc = parts.size();
	const size_t numLinesSM = (size_t)numLines[m_S]*numLines[m_M];
	// the sets and profiles of the chunks into those of the component, in chunk order
	for (int q=0; q<5; ++q)
		r.profile[q].clear();
	r.runs.clear();
	r.sets.clear();
	r.poles.clear();
	std::map<SetKey, uint32_t> setIndex;
	std::map<std::vector<float>, uint32_t> profileIndex;
	for (unsigned int c=0; c<nc; ++c)
	{
		BuildPart& P = parts[c];
		for (int k=0; k<6; ++k)
			count[k] += P.count[k];
		std::map<uint32_t, uint32_t> profileMap;   // local start -> start in the component
		for (const auto& pr : P.profileIndex)
		{
			auto pit = profileIndex.find(pr.first);
			if (pit==profileIndex.end())
			{
				const size_t len = pr.first.size()/5;
				if (r.profile[0].size()+len > 0xffffffffu)
					throw std::length_error("CellModel: more than 2^32 cells of UPML profiles in a component");
				pit = profileIndex.insert(std::make_pair(pr.first, (uint32_t)r.profile[0].size())).first;
				for (int q=0; q<5; ++q)
					r.profile[q].insert(r.profile[q].end(), pr.first.begin()+q*len, pr.first.begin()+(q+1)*len);
			}
			profileMap[pr.second] = pit->second;
		}
		std::vector<uint32_t> setMap(P.sets.size());
		for (size_t k=0; k<P.sets.size(); ++k)
		{
			SetKey sk = P.keys[k];
			CellModel_Set set = P.sets[k];
			if (set.cls==CellModel_Set::UPML_PROFILE)
			{
				set.offset = profileMap.at(set.offset);
				std::get<2>(sk) = set.offset;
			}
			auto it = setIndex.find(sk);
			if (it==setIndex.end())
			{
				if (set.cls!=CellModel_Set::UPML_PROFILE)
				{
					const uint32_t local = set.offset;
					set.offset = (uint32_t)r.poles.size();
					r.poles.insert(r.poles.end(), P.poles.begin()+local, P.poles.begin()+local+set.nl+set.nd);
				}
				it = setIndex.insert(std::make_pair(sk, (uint32_t)r.sets.size())).first;
				r.sets.push_back(set);
			}
			setMap[k] = it->second;
		}
		for (CellModel_Run& run : P.runs)
			run.set = setMap[run.set];
		// freed, all but the runs
		P.setIndex.clear();
		P.profileIndex.clear();
		std::vector<SetKey>().swap(P.keys);
		std::vector<CellModel_Set>().swap(P.sets);
		std::vector<CellModel_Pole>().swap(P.poles);
		for (int q=0; q<5; ++q)
			std::vector<float>().swap(P.profile[q]);
	}

	// the runs in line order
	r.first.assign(numLinesSM + 1, 0);
	size_t total = 0;
	for (const BuildPart& P : parts)
		total += P.runs.size();
	r.runs.reserve(total);
	for (size_t line=0; line<numLinesSM; ++line)
	{
		r.first[line] = r.runs.size();
		const CellModel_Run* l = parts[where.chunk[line]].runs.data() + where.first[line];
		r.runs.insert(r.runs.end(), l, l + where.count[line]);
	}
	r.first.back() = r.runs.size();
	std::vector<BuildPart>().swap(parts);
	// the state of the UPML and DISP runs, now that their lengths are known
	size_t state = 0;
	for (CellModel_Run& run : r.runs)
	{
		const CellModel_Set& set = r.sets[run.set];
		const size_t len = run.stop - run.start;
		if ((set.cls!=CellModel_Set::UPML) && (set.cls!=CellModel_Set::UPML_PROFILE) && (set.cls!=CellModel_Set::DISP))
			continue;
		run.u = state;
		if ((set.cls==CellModel_Set::UPML) || (set.cls==CellModel_Set::UPML_PROFILE))
			state += len;
		else
		{
			for (unsigned int p=0; p<set.nl; ++p)
				state += ((r.poles[set.offset+p].k_lor!=0) ? 2 : 1)*len;
			state += set.nd*len;
		}
	}
	r.state = state;
}

namespace
{
//! what BuildFromKeys() finds of a component on a range of lines, each set with its own index until the ranges are merged
struct KeyPart
{
	typedef std::array<uint32_t, CellModel::DIRECT_WORDS> Key;
	struct KeyHash
	{
		size_t operator()(const Key& k) const
		{
			uint64_t h = 1469598103934665603ull;
			for (uint32_t w : k)
				h = (h ^ w)*1099511628211ull;
			return (size_t)(h ^ (h>>32));
		}
	};
	struct Raw
	{
		uint32_t start, stop, key;
		bool operator==(const Raw& o) const {return (start==o.start) && (stop==o.stop) && (key==o.key);}
	};
	enum : uint32_t {NONE = 0xffffffffu};

	// the keys as they are met, and the set of each once a finished line has it
	std::unordered_map<Key, uint32_t, KeyHash> keyIds;
	std::vector<Key> keys;
	std::vector<CellModel_Set> keySets;
	std::vector<uint32_t> keyOrder;
	// the sets in the order of the finished lines: a key, or a profile
	struct Set {uint32_t key; const std::vector<float>* profile;};
	std::vector<Set> sets;
	std::map<std::vector<float>, uint32_t> profiles;
	std::vector<CellModel_Run> runs;
	std::vector<uint32_t> lineRuns;
	std::vector<uint64_t> lineState;

	uint32_t KeyId(const uint32_t* k, size_t stride)
	{
		Key key;
		for (int w=0; w<CellModel::DIRECT_WORDS; ++w)
			key[w] = k[w*stride];
		if (!keys.empty() && (keys[last]==key))
			return last;
		auto it = keyIds.find(key);
		if (it==keyIds.end())
		{
			it = keyIds.emplace(key, (uint32_t)keys.size()).first;
			keys.push_back(key);
			keySets.push_back(CellModel::DirectSet(k, stride));
			keyOrder.push_back(NONE);
		}
		last = it->second;
		return last;
	}

	//! the runs of the next line from its runs of equal keys, short UPML ones merged to a profile as in CellModel::BuildLines()
	void FinishLine(const std::vector<Raw>& raw, bool sameAsLast)
	{
		if (sameAsLast)
		{
			const uint32_t count = lineRuns.back();
			const size_t from = runs.size()-count;
			for (uint32_t i=0; i<count; ++i)
			{
				const CellModel_Run r = runs[from+i];
				runs.push_back(r);
			}
			lineRuns.push_back(count);
			lineState.push_back(lineState.back());
			return;
		}
		for (const Raw& r : raw)
			if (keyOrder[r.key]==NONE)
			{
				keyOrder[r.key] = (uint32_t)sets.size();
				sets.push_back(Set{r.key, NULL});
			}
		const size_t first = runs.size();
		uint64_t state = 0;
		for (size_t i=0; i<raw.size(); )
		{
			size_t j = i+1;
			const bool upml = (keySets[raw[i].key].cls==CellModel_Set::UPML);
			if (upml)
				while ((j<raw.size()) && (keySets[raw[j].key].cls==CellModel_Set::UPML) && (raw[j].start==raw[j-1].stop))
					++j;
			const uint32_t start = raw[i].start, len = raw[j-1].stop - start;
			if (upml)
				state += len;
			if ((j-i<2) || (len >= 4*(j-i)))
			{
				for (; i<j; ++i)
					runs.push_back(CellModel_Run{raw[i].start, raw[i].stop, keyOrder[raw[i].key], 0});
				continue;
			}
			values.resize(5*(size_t)len);
			for (; i<j; ++i)
			{
				const CellModel_Set& s = keySets[raw[i].key];
				for (uint32_t c=raw[i].start-start; c<raw[i].stop-start; ++c)
				{
					values[0*len+c] = (float)s.m;
					values[1*len+c] = s.vv;
					values[2*len+c] = s.uvv;
					values[3*len+c] = s.ufo;
					values[4*len+c] = s.ufn;
				}
			}
			auto it = profiles.find(values);
			if (it==profiles.end())
			{
				it = profiles.emplace(values, (uint32_t)sets.size()).first;
				sets.push_back(Set{NONE, &it->first});
			}
			runs.push_back(CellModel_Run{start, start+len, it->second, 0});
		}
		lineRuns.push_back((uint32_t)(runs.size()-first));
		lineState.push_back(state);
	}

private:
	uint32_t last = 0;
	std::vector<float> values;
};
}

bool CellModel::BuildFromKeys(unsigned int chunks, size_t count[6])
{
	if (!NoDirectKeys().empty())
		return false;
	const int F = m_F, S = m_S, M = m_M;
	// the lines in the order of BuildLines(), and its chunks: the order of the sets and profiles follows from them
	const int A = (S==2) ? M : S, B = (S==2) ? S : M;
	const unsigned int nA = numLines[A], nB = numLines[B], nF = numLines[F], nx = numLines[0], ny = numLines[1], nz = numLines[2];
	const unsigned int TX = 8;   // lines along x at a time, which the UPML coefficients of the operator are contiguous along
	const unsigned int numThreads = AvailableThreads();
	const unsigned int nc = std::max(1u, std::min(chunks, nA));
	struct Range {unsigned int a0, a1, chunk;};
	std::vector<Range> ranges;
	const unsigned int step = std::max((A==0) ? TX : 1u, nA/(4*numThreads));
	for (unsigned int c=0; c<nc; ++c)
	{
		const unsigned int end = (unsigned int)((size_t)nA*(c+1)/nc);
		for (unsigned int a=(unsigned int)((size_t)nA*c/nc); a<end; a+=step)
			ranges.push_back(Range{a, std::min(end, a+step), c});
	}

	const size_t lineWords = (size_t)3*DIRECT_WORDS*nz;
	struct Scratch
	{
		std::vector<uint32_t> keys, before, diff;   // the keys of a block, after those of the last line of the block before
		std::vector<float> co;
		std::vector< std::vector<KeyPart::Raw> > raw[3];   // per line of a block
		size_t count[6] = {0, 0, 0, 0, 0, 0};
		bool valid = true;
	};
	std::vector<Scratch> scratch(numThreads);
	std::vector<uint8_t> zeroVolt(m_SkipInert ? (size_t)nx*ny*nz : 0, 0);

	for (int f=0; f<2; ++f)
	{
		std::vector< std::array<KeyPart, 3> > parts(ranges.size());
		ParallelForEach(ranges.size(), numThreads, [&](unsigned int t, size_t r) {
			Scratch& s = scratch[t];
			const unsigned int blockA = (A==0) ? TX : 1;
			s.keys.resize((TX+1)*lineWords);
			s.before.resize((F==1) ? TX*lineWords : 0);
			s.diff.resize(nz);
			for (int n=0; n<3; ++n)
				s.raw[n].resize((size_t)blockA*nB);
			for (unsigned int a0=ranges[r].a0; a0<ranges[r].a1; a0+=blockA)
			{
				const unsigned int a1 = std::min(ranges[r].a1, a0+blockA);
				for (int n=0; n<3; ++n)
					for (std::vector<KeyPart::Raw>& l : s.raw[n])
						l.clear();
				// the nodes of the block, x and y in the order of the loops, z inside
				const unsigned int xa = (A==0) ? a0 : 0, xb = (A==0) ? a1 : nx;
				const unsigned int ya = (A==1) ? a0 : 0, yb = (A==1) ? a1 : ny;
				uint32_t* cur = s.keys.data() + lineWords;
				for (unsigned int y=ya; y<yb; ++y)
					for (unsigned int x0=xa; x0<xb; x0+=TX)
					{
						const unsigned int x1 = std::min(xb, x0+TX);
						s.valid = LineKeys(f, x0, x1, y, cur, zeroVolt, s.co, s.count, false) && s.valid;
						for (unsigned int x=x0; x<x1; ++x)
							for (int n=0; n<3; ++n)
							{
								const uint32_t* k = cur + (x-x0)*lineWords + (size_t)n*DIRECT_WORDS*nz;
								KeyPart& P = parts[r][n];
								if (F==2)
								{
									std::vector<KeyPart::Raw>& raw = s.raw[n][(A==0) ? (size_t)(x-a0)*nB + y : x];
									KeyChanges(k+1, k, nz-1, nz, s.diff.data()+1);
									s.diff[0] = 1;
									for (uint32_t z=0; z<nz; ++z)
										if (s.diff[z]!=0)
										{
											if (!raw.empty() && (raw.back().stop==KeyPart::NONE))
												raw.back().stop = z;
											if (k[DIRECT_CLASS*nz + z]!=DIRECT_SKIP)
												raw.push_back(KeyPart::Raw{z, KeyPart::NONE, P.KeyId(k+z, nz)});
										}
									continue;
								}
								// along x or y: the lines of all z at once, against the nodes before
								const uint32_t pos = (F==0) ? x : y;
								if (pos==0)
									std::fill(s.diff.begin(), s.diff.end(), 1u);
								else if (KeyChanges(k, (F==0) ? k-lineWords : s.before.data() + (k-cur), nz, nz, s.diff.data())==0)
									continue;
								std::vector<KeyPart::Raw>* raw = &s.raw[n][(F==0) ? 0 : (size_t)(x-a0)*nB];
								for (uint32_t z=0; z<nz; ++z)
									if (s.diff[z]!=0)
									{
										if (!raw[z].empty() && (raw[z].back().stop==KeyPart::NONE))
											raw[z].back().stop = pos;
										if (k[DIRECT_CLASS*nz + z]!=DIRECT_SKIP)
											raw[z].push_back(KeyPart::Raw{pos, KeyPart::NONE, P.KeyId(k+z, nz)});
									}
							}
						if (F==0)
							std::memcpy(s.keys.data(), cur + (x1-x0-1)*lineWords, lineWords*sizeof(uint32_t));
						if (F==1)
							std::memcpy(s.before.data(), cur, (x1-x0)*lineWords*sizeof(uint32_t));
					}
				for (int n=0; n<3; ++n)
					for (size_t l=0; l<(size_t)(a1-a0)*nB; ++l)
					{
						std::vector<KeyPart::Raw>& raw = s.raw[n][l];
						if (!raw.empty() && (raw.back().stop==KeyPart::NONE))
							raw.back().stop = nF;
						parts[r][n].FinishLine(raw, (l>0) && (raw==s.raw[n][l-1]));
					}
			}
		});
		for (const Scratch& s : scratch)
			if (!s.valid)
				return false;

		ParallelFor(3, std::min(3u, numThreads), [&](unsigned int, size_t n0, size_t n1) {
			for (size_t n=n0; n<n1; ++n)
			{
				CellModel_Component& c = m_Comp[f][n];
				c.runs.clear();
				c.sets.clear();
				c.poles.clear();
				for (int q=0; q<5; ++q)
					c.profile[q].clear();
				// the profiles sorted within a chunk, the sets in the order of the lines, as MergeParts()
				std::map<std::vector<float>, uint32_t> profileIndex;
				std::map<KeyPart::Key, uint32_t> keyIndex;
				std::unordered_map<uint32_t, uint32_t> profileSet;   // by the offset
				std::vector< std::vector<uint32_t> > remap(ranges.size());
				for (size_t r0=0; r0<ranges.size(); )
				{
					size_t r1 = r0;
					std::set<std::vector<float> > sorted;
					for (; (r1<ranges.size()) && (ranges[r1].chunk==ranges[r0].chunk); ++r1)
						for (const auto& p : parts[r1][n].profiles)
							sorted.insert(p.first);
					for (const std::vector<float>& p : sorted)
						if (profileIndex.count(p)==0)
						{
							const size_t len = p.size()/5;
							if (c.profile[0].size()+len > 0xffffffffu)
								throw std::length_error("CellModel: more than 2^32 cells of UPML profiles in a component");
							profileIndex.emplace(p, (uint32_t)c.profile[0].size());
							for (int q=0; q<5; ++q)
								c.profile[q].insert(c.profile[q].end(), p.begin()+q*len, p.begin()+(q+1)*len);
						}
					for (; r0<r1; ++r0)
					{
						const KeyPart& P = parts[r0][n];
						remap[r0].reserve(P.sets.size());
						for (const KeyPart::Set& s : P.sets)
						{
							const uint32_t next = (uint32_t)c.sets.size();
							if (s.profile==NULL)
							{
								auto it = keyIndex.emplace(P.keys[s.key], next);
								if (it.second)
									c.sets.push_back(P.keySets[s.key]);
								remap[r0].push_back(it.first->second);
								continue;
							}
							const uint32_t offset = profileIndex.at(*s.profile);
							auto it = profileSet.emplace(offset, next);
							if (it.second)
							{
								CellModel_Set set = CellModel_Set();
								set.cls = CellModel_Set::UPML_PROFILE;
								set.m = 1;   // the kernel's a is then the slow factor, the profile has m
								set.offset = offset;
								c.sets.push_back(set);
							}
							remap[r0].push_back(it.first->second);
						}
					}
				}

				// the runs and their state in line order: split, then mid
				const size_t lines = (size_t)numLines[S]*numLines[M];
				std::vector<uint64_t> state(lines);
				c.first.assign(lines+1, 0);
				auto lineOf = [&](size_t a, size_t b) {return (A==S) ? a*nB + b : b*nA + a;};
				for (size_t r=0; r<ranges.size(); ++r)
					for (unsigned int a=ranges[r].a0; a<ranges[r].a1; ++a)
						for (unsigned int b=0; b<nB; ++b)
						{
							const size_t l = (size_t)(a-ranges[r].a0)*nB + b;
							c.first[lineOf(a, b)] = parts[r][n].lineRuns[l];
							state[lineOf(a, b)] = parts[r][n].lineState[l];
						}
				uint64_t runs = 0, states = 0;
				for (size_t l=0; l<lines; ++l)
				{
					const uint64_t cr = c.first[l], cs = state[l];
					c.first[l] = runs;
					state[l] = states;
					runs += cr;
					states += cs;
				}
				c.first[lines] = runs;
				c.state = states;
				c.runs.resize(runs);
				ParallelForEach(ranges.size(), std::max(1u, numThreads/3), [&](unsigned int, size_t r) {
					const KeyPart& P = parts[r][n];
					const CellModel_Run* from = P.runs.data();
					size_t l = 0;
					for (unsigned int a=ranges[r].a0; a<ranges[r].a1; ++a)
						for (unsigned int b=0; b<nB; ++b, ++l)
						{
							CellModel_Run* to = c.runs.data() + c.first[lineOf(a, b)];
							uint64_t u = state[lineOf(a, b)];
							for (uint32_t i=0; i<P.lineRuns[l]; ++i, ++from, ++to)
							{
								*to = *from;
								to->set = remap[r][from->set];
								const CellModel_Set::Class cls = c.sets[to->set].cls;
								if ((cls==CellModel_Set::UPML) || (cls==CellModel_Set::UPML_PROFILE))
								{
									to->u = u;
									u += to->stop - to->start;
								}
							}
						}
				});
			}
		});
	}
	for (const Scratch& s : scratch)
		for (int k=0; k<6; ++k)
			count[k] += s.count[k];
	return true;
}

void CellModel::Build(int F, int S, int M)
{
	m_F = F;
	m_S = S;
	m_M = M;
	size_t count[6] = {0, 0, 0, 0, 0, 0};
	// two chunks per component: on 16 threads nearly the gain of three (inhomogeneous L 1.75 s, 1.70 s, one
	// 2.2 s), for less memory: what the chunks free stays in the allocator's thread arenas (three ~1 byte per cell)
	const unsigned int chunks = std::min(2u, std::max(1u, AvailableThreads()/6));
	if (!BuildFromKeys(chunks, count))
	{
		std::fill(count, count+6, (size_t)0);
		size_t counts[2][3][6] = {};
		// the lines are walked in the order of the operator's circuit values in memory, z fastest, else every
		// line along a slow axis misses the cache; MergeParts() puts their runs in line order
		const int A = (S==2) ? M : S, B = (S==2) ? S : M;
		// a thread per component, its lines in chunks on threads of their own, each chunk with its own sets
		ParallelFor(6, 6, [&](unsigned int, size_t c0, size_t c1) {
			for (size_t c=c0; c<c1; ++c)
			{
				const int f = (int)c/3, n = (int)c%3;
				const size_t numLinesSM = (size_t)numLines[S]*numLines[M];
				LineRuns where;
				where.chunk.assign(numLinesSM, 0);
				where.first.assign(numLinesSM, 0);
				where.count.assign(numLinesSM, 0);
				const unsigned int nc = std::max(1u, std::min(chunks, numLines[A]));
				std::vector<BuildPart> parts(nc);
				std::vector<unsigned int> a0(nc+1);
				for (unsigned int k=0; k<=nc; ++k)
					a0[k] = (unsigned int)((size_t)numLines[A]*k/nc);
				ParallelFor(nc, nc, [&](unsigned int, size_t k0, size_t k1) {
					for (size_t k=k0; k<k1; ++k)
						BuildLines(f, n, A, B, (uint32_t)k, a0[k], a0[k+1], parts[k], where);
				});
				MergeParts(f, n, parts, where, counts[f][n]);
			}
		});

		for (int f=0; f<2; ++f)
			for (int n=0; n<3; ++n)
				for (int c=0; c<6; ++c)
					count[c] += counts[f][n][c];
	}

	if (g_settings.GetVerboseLevel()>0)
	{
		size_t runs = 0, sets = 0;
		for (int f=0; f<2; ++f)
			for (int n=0; n<3; ++n)
			{
				runs += m_Comp[f][n].runs.size();
				sets += m_Comp[f][n].sets.size();
			}
		const double cells = count[0] + count[1] + count[2] + count[3] + count[4] + count[5];
		cout << "CellModel: " << runs << " runs (" << runs*sizeof(CellModel_Run)/1048576.0 << " MiB), " << sets
		     << " coefficient sets, mean length " << cells/runs << "; cells zero "
		     << 100.0*count[0]/cells << " %, lossless " << 100.0*count[1]/cells << " %, lossy "
		     << 100.0*count[2]/cells << " %, upml " << 100.0*count[3]/cells << " %, dispersive "
		     << 100.0*count[4]/cells << " %, inert (skipped) " << 100.0*count[5]/cells << " %" << endl;
		// the same as counts, for scripts (python/Tests/CPU_CellModel.py)
		cout << "CellModel: counts: runs " << runs << ", sets " << sets << ", zero " << count[0] << ", lossless " << count[1]
		     << ", lossy " << count[2] << ", upml " << count[3] << ", dispersive " << count[4] << ", inert " << count[5] << endl;
	}
}

std::string CellModel::NoDirectKeys() const
{
	if (Op->GetMeshType()!=CARTESIAN)
		return "not a Cartesian mesh";
	for (size_t n=0; n<Op->GetNumberOfExtentions(); ++n)
		if (dynamic_cast<const Operator_Ext_Dispersive*>(Op->GetExtension(n)))
			return "a dispersive material";
	if (!m_UPML.empty() && m_UPMLMask[0].empty())
		return "more than 64 UPML regions";
	for (const Operator_Ext_UPML* u : m_UPML)
		for (const ArrayLib::ArrayNIJK<FDTD_FLOAT>* a : {&u->vv, &u->vvfo, &u->vvfn, &u->ii, &u->iifo, &u->iifn})
			if (a->layout()!="NIJK")
				return "the memory layout of the UPML";
	return "";
}

std::string CellModel::NoDirectBuild(bool graded) const
{
	if ((Op->GetMeshType()==CARTESIAN) && (Op->GetDebugFlags()!=Operator::None))
		return "operator debugging";
	const std::string why = NoDirectKeys();
	if (!why.empty())
		return why;
	for (int a=0; a<3 && !graded; ++a)
	{
		const double d = Op->GetDiscLine(a, 1) - Op->GetDiscLine(a, 0);
		for (unsigned int i=1; i+1<numLines[a]; ++i)
			if (std::fabs(Op->GetDiscLine(a, i+1) - Op->GetDiscLine(a, i) - d) > 1e-6*std::fabs(d))
				return "a graded mesh";
	}
	return "";
}

static inline uint32_t FloatWord(float x)
{
	x += 0.0f;   // -0 is 0, as the comparison of two keys has it
	uint32_t w;
	std::memcpy(&w, &x, sizeof(w));
	return w;
}

static inline float WordFloat(uint32_t w)
{
	float x;
	std::memcpy(&x, &w, sizeof(x));
	return x;
}

// the sign and QuantiseM(), which has 31 bits, in one word
static inline uint32_t PackM(double m)
{
	uint64_t b;
	std::memcpy(&b, &m, sizeof(b));
	const uint64_t q = ((b & ~(1ull<<63)) + (1ull<<(M_DROP_BITS-1))) >> M_DROP_BITS;
	return (m!=0) ? ((uint32_t)q | ((m>0) ? 0u : (1u<<31))) : 0u;
}

CellModel_Set CellModel::DirectSet(const uint32_t* key, size_t stride)
{
	CellModel_Set set = CellModel_Set();
	set.cls = (CellModel_Set::Class)key[DIRECT_CLASS*stride];
	const uint32_t m = key[DIRECT_M*stride];
	set.m = (m & (1u<<31)) ? -DequantiseM(m & ~(1u<<31)) : DequantiseM(m);
	set.vv = WordFloat(key[DIRECT_VV*stride]);
	set.uvv = WordFloat(key[DIRECT_UVV*stride]);
	set.ufo = WordFloat(key[DIRECT_UFO*stride]);
	set.ufn = WordFloat(key[DIRECT_UFN*stride]);
	return set;
}

bool CellModel::GetDirectKeys(int f, unsigned int x0, unsigned int x1, unsigned int y, uint32_t* keys,
                              std::vector<uint8_t>& zeroVolt, std::vector<float>& scratch, size_t count[6]) const
{
	return LineKeys(f, x0, x1, y, keys, zeroVolt, scratch, count, false);
}

bool CellModel::LineKeys(int f, unsigned int x0, unsigned int x1, unsigned int y, uint32_t* keys,
                         std::vector<uint8_t>& zeroVolt, std::vector<float>& scratch, size_t count[6], bool all) const
{
	const size_t nz = numLines[2], sy = nz, sx = nz*numLines[1];
	const unsigned int last = ((f==0) || all) ? 0 : 1;   // the currents are updated on [0, numLines-1) per axis
	const bool skipInert = m_SkipInert && !all;
	const unsigned int nx = x1-x0;
	const unsigned int xe = (y+last<numLines[1]) ? std::min(x1, numLines[0]-last) : x0;
	const size_t ze = nz-last;
	bool valid = true;

	// the coefficients of all lines
	scratch.resize(6*nx*nz);
	float* co = scratch.data();   // [x-x0][n][self, curl][z]
	const Coeffs_EC* ec = dynamic_cast<const Coeffs_EC*>(Op->GetCoeffs());
	if (ec)
	{
		const EC_Lines lines = Operator_Ext_UPML::GetECLines(Op);
		for (unsigned int x=x0; x<xe; ++x)
			ec->GetLine(lines, f, x, y, (unsigned int)ze, nz, co + (size_t)(x-x0)*6*nz);
	}
	else
	{
		unsigned int pos[3];
		pos[1] = y;
		for (pos[0]=x0; pos[0]<xe; ++pos[0])
			for (int n=0; n<3; ++n)
				for (pos[2]=0; pos[2]<ze; ++pos[2])
				{
					float* c = co + ((pos[0]-x0)*6 + 2*n)*nz + pos[2];
					Op->GetCoeffPair(f, n, pos, c[0], c[nz]);
				}
	}

	for (unsigned int x=x0; x<x1; ++x)
		for (int n=0; n<3; ++n)
		{
			uint32_t* k = keys + ((size_t)(x-x0)*3 + n)*DIRECT_WORDS*nz;
			uint32_t *cls = k + DIRECT_CLASS*nz, *km = k + DIRECT_M*nz, *kvv = k + DIRECT_VV*nz;
			std::fill(k, k + DIRECT_WORDS*nz, 0u);
			const size_t stop = (x<xe) ? ze : 0;
			std::fill(cls + stop, cls + nz, DIRECT_SKIP);
			if (stop==0)
				continue;
			const float *self = co + ((size_t)(x-x0)*6 + 2*n)*nz, *curl = self + nz;
			// as GetCellKey(), in the same order of operations
			const double gxy = m_G[f][n][0][x] * m_G[f][n][1][y];
			const double* gz = m_G[f][n][2].data();
			unsigned int nan = 0;
			for (size_t z=0; z<stop; ++z)
			{
				km[z] = PackM(curl[z]/(gxy*gz[z]));
				kvv[z] = FloatWord(self[z]);
				cls[z] = ((self[z]==0) && (curl[z]==0)) ? (uint32_t)CellModel_Set::ZERO
				       : ((self[z]==1.0f) ? (uint32_t)CellModel_Set::LOSSLESS : (uint32_t)CellModel_Set::LOSSY);
				nan |= (self[z]!=self[z]) | (curl[z]!=curl[z]);
			}
			const uint64_t mxy = m_UPML.empty() ? 0 : (m_UPMLMask[0][x] & m_UPMLMask[1][y]);
			for (size_t z=0; (mxy!=0) && (z<stop); )
			{
				const uint64_t m = mxy & m_UPMLMask[2][z];
				size_t z1 = z+1;
				while ((z1<stop) && ((mxy & m_UPMLMask[2][z1])==m))
					++z1;
				if (m!=0)
				{
					// the first region that covers the node, as FindUPML()
					unsigned int u = 0;
					while (!((m>>u) & 1))
						++u;
					const Operator_Ext_UPML* e = m_UPML[u];
					const uint32_t l[3] = {x-e->m_StartPos[0], y-e->m_StartPos[1], (uint32_t)z-e->m_StartPos[2]};
					const float* a = (f==0) ? &e->vv(n, l[0], l[1], l[2])   : &e->ii(n, l[0], l[1], l[2]);
					const float* o = (f==0) ? &e->vvfo(n, l[0], l[1], l[2]) : &e->iifo(n, l[0], l[1], l[2]);
					const float* w = (f==0) ? &e->vvfn(n, l[0], l[1], l[2]) : &e->iifn(n, l[0], l[1], l[2]);
					uint32_t *ka = k + DIRECT_UVV*nz + z, *ko = k + DIRECT_UFO*nz + z, *kw = k + DIRECT_UFN*nz + z;
					for (size_t i=0; i<z1-z; ++i)
					{
						cls[z+i] = CellModel_Set::UPML;
						ka[i] = FloatWord(a[i]);
						ko[i] = FloatWord(o[i]);
						kw[i] = FloatWord(w[i]);
						nan |= (a[i]!=a[i]) | (o[i]!=o[i]) | (w[i]!=w[i]);
					}
				}
				z = z1;
			}
			valid = valid && (nan==0);

			const size_t line = x*sx + y*sy;
			if (skipInert && (f==0) && (x>0) && (x+1<numLines[0]) && (y>0) && (y+1<numLines[1]))
			{
				for (size_t z=1; z+1<nz; ++z)
					if ((cls[z]==CellModel_Set::ZERO) && (m_ExcitedVolt.empty() || (m_ExcitedVolt.count(3*(line+z) + n)==0)))
						zeroVolt[line+z] |= (uint8_t)(1u<<n);
			}
			if (skipInert && (f==1))
			{
				// as IsInertCurr()
				const size_t step[3] = {sx, sy, 1};
				const int nP = (n+1)%3, nPP = (n+2)%3;
				const uint8_t *v = zeroVolt.data() + line, *vP = v + step[nP], *vPP = v + step[nPP];
				const uint8_t both = (uint8_t)((1u<<nP) | (1u<<nPP));
				for (size_t z=0; z<stop; ++z)
					if (((v[z] & both)==both) && ((vP[z]>>nPP) & 1) && ((vPP[z]>>nP) & 1) && (cls[z]==CellModel_Set::LOSSLESS))
					{
						for (int w=0; w<DIRECT_WORDS; ++w)
							k[w*nz + z] = 0;
						cls[z] = DIRECT_SKIP;
						++count[5];
					}
			}
			size_t c[4] = {0, 0, 0, 0};
			for (size_t z=0; z<stop; ++z)
				for (uint32_t q=0; q<4; ++q)
					c[q] += (cls[z]==q);
			for (int q=0; q<4; ++q)
				count[q] += c[q];
		}
	return valid;
}

void CellModel::Dump(const std::string& filename) const
{
	const std::string fn = filename + ".h5";
	cout << "CellModel: dumping the cell model to hdf5 file: " << fn << endl;
	HDF5_File_Writer h5(fn);
	std::vector<double> lines[3];
	const double* lp[3];
	for (int a=0; a<3; ++a)
	{
		lines[a].resize(numLines[a]);
		for (unsigned int i=0; i<numLines[a]; ++i)
			lines[a][i] = Op->GetDiscLine(a, i);
		lp[a] = lines[a].data();
	}
	bool ok = h5.WriteRectMesh(numLines, lp, Op->GetMeshType(), Op->GetGridDelta());

	const int F = m_F, S = m_S, M = m_M;
	std::string fused, notFused;
	for (const Operator_Extension* e : m_Fused)
		fused += (fused.empty() ? "" : "; ") + e->GetExtensionName();
	for (const std::string& w : m_NotFused)
		notFused += (notFused.empty() ? "" : "; ") + w;
	h5.SetCurrentGroup("/CellModel");
	ok &= h5.WriteAttribute("/CellModel", "fast_axis", F);
	ok &= h5.WriteAttribute("/CellModel", "split_axis", S);
	ok &= h5.WriteAttribute("/CellModel", "mid_axis", M);
	ok &= h5.WriteAttribute("/CellModel", "skip_inert", m_SkipInert);
	ok &= h5.WriteAttribute("/CellModel", "classes", std::string("0 ZERO, 1 LOSSLESS, 2 LOSSY, 3 UPML, 4 DISP, 5 UPML_PROFILE, 6 inert (in no run), -1 not updated"));
	ok &= h5.WriteAttribute("/CellModel", "fused", fused);
	ok &= h5.WriteAttribute("/CellModel", "not_fused", notFused);

	const char* field[2] = {"volt", "curr"};
	const char* comp[3] = {"x", "y", "z"};
	for (int f=0; f<2; ++f)
	{
		const std::string grp = std::string("/CellModel/") + field[f];
		unsigned int nl[3] = {numLines[0], numLines[1], numLines[2]};
		ArrayLib::ArrayNIJK<float> cls("class", nl), set("set", nl), run("run", nl);
		const unsigned int last = (f==0) ? 0 : 1;   // the currents end a line earlier on every axis
		std::vector<double> counts(7, 0);
		for (int n=0; n<3; ++n)
		{
			const CellModel_Component& c = m_Comp[f][n];
			unsigned int pos[3];
			for (pos[S]=0; pos[S]<numLines[S]; ++pos[S])
				for (pos[M]=0; pos[M]<numLines[M]; ++pos[M])
				{
					const bool updated = (pos[S]+last<numLines[S]) && (pos[M]+last<numLines[M]);
					for (pos[F]=0; pos[F]<numLines[F]; ++pos[F])
					{
						// a cell of an updated line in no run is an inert current
						const bool inLine = updated && (pos[F]+last<numLines[F]);
						cls(n, pos[0], pos[1], pos[2]) = inLine ? 6 : -1;
						set(n, pos[0], pos[1], pos[2]) = -1;
						run(n, pos[0], pos[1], pos[2]) = 0;
					}
					if (!updated)
						continue;
					const size_t line = (size_t)pos[S]*numLines[M] + pos[M];
					for (uint64_t i=c.first[line]; i<c.first[line+1]; ++i)
					{
						const CellModel_Run& r = c.runs[i];
						for (pos[F]=r.start; pos[F]<r.stop; ++pos[F])
						{
							cls(n, pos[0], pos[1], pos[2]) = c.sets[r.set].cls;
							set(n, pos[0], pos[1], pos[2]) = r.set;
							run(n, pos[0], pos[1], pos[2]) = r.stop - r.start;
						}
					}
				}
			for (pos[0]=0; pos[0]<numLines[0]; ++pos[0])
				for (pos[1]=0; pos[1]<numLines[1]; ++pos[1])
					for (pos[2]=0; pos[2]<numLines[2]; ++pos[2])
					{
						const int k = (int)cls(n, pos[0], pos[1], pos[2]);
						if (k>=0)
							counts[k] += 1;
					}
		}
		h5.SetCurrentGroup(grp);
		ok &= h5.WriteVectorField("class", cls);
		ok &= h5.WriteVectorField("set", set);
		ok &= h5.WriteVectorField("run", run);
		ok &= h5.WriteAttribute(grp, "counts", counts);

		// the model of each component as the kernels read it
		for (int n=0; n<3; ++n)
		{
			const CellModel_Component& c = m_Comp[f][n];
			const std::string cg = grp + "/" + comp[n];
			h5.SetCurrentGroup(cg);
			std::vector<double> tab;
			for (const CellModel_Set& s : c.sets)
			{
				const double row[10] = {(double)s.cls, s.m, s.vv, s.uvv, s.ufo, s.ufn, (double)s.offset, (double)s.nl, (double)s.nd, s.share};
				tab.insert(tab.end(), row, row+10);
			}
			if (!c.sets.empty())
			{
				size_t dims[2] = {c.sets.size(), 10};
				ok &= h5.WriteData("sets", tab.data(), 2, dims);
				ok &= h5.WriteAttribute(cg + "/sets", "columns", std::string("class, m, vv, uvv, ufo, ufn, offset, nl, nd, share"));
			}
			tab.clear();
			for (const CellModel_Run& r : c.runs)
			{
				const double row[4] = {(double)r.start, (double)r.stop, (double)r.set, (double)r.u};
				tab.insert(tab.end(), row, row+4);
			}
			if (!c.runs.empty())
			{
				size_t dims[2] = {c.runs.size(), 4};
				ok &= h5.WriteData("runs", tab.data(), 2, dims);
				ok &= h5.WriteAttribute(cg + "/runs", "columns", std::string("start, stop (along the fast axis), set, state offset"));
			}
			std::vector<double> first(c.first.begin(), c.first.end());
			size_t nfirst[1] = {first.size()};
			ok &= h5.WriteData("first", first.data(), 1, nfirst);
			ok &= h5.WriteAttribute(cg + "/first", "lines", std::string("the first run of line split*N_mid + mid, plus the end"));
			if (!c.poles.empty())
			{
				std::vector<float> p;
				for (const CellModel_Pole& q : c.poles)
				{
					p.push_back(q.k_int);
					p.push_back(q.k_ext);
					p.push_back(q.k_lor);
				}
				size_t dims[2] = {c.poles.size(), 3};
				ok &= h5.WriteData("poles", p.data(), 2, dims);
				ok &= h5.WriteAttribute(cg + "/poles", "columns", std::string("k_int, k_ext, k_lor (Debye: relax, drive, 0)"));
			}
			if (!c.profile[0].empty())
			{
				std::vector<float> p;
				for (int q=0; q<5; ++q)
					p.insert(p.end(), c.profile[q].begin(), c.profile[q].end());
				size_t dims[2] = {5, c.profile[0].size()};
				ok &= h5.WriteData("profile", p.data(), 2, dims);
				ok &= h5.WriteAttribute(cg + "/profile", "rows", std::string("m, vv, uvv, ufo, ufn"));
			}
			ok &= h5.WriteAttribute(cg, "state", c.state);
		}
	}
	if (!ok)
		std::cerr << "CellModel::Dump: Error: can't write file " << fn << "... incomplete!" << endl;
}
