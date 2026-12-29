/*
*	Copyright (C) 2010-2026 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>

#include "operator_coeffs.h"
#include "operator.h"
#include "ec_table.h"
#include "tools/global.h"

using std::cout;
using std::endl;

// ----------------------------------------------------------------------------

Coeffs_Basic::Coeffs_Basic()
{
	vv = NULL;
	vi = NULL;
	iv = NULL;
	ii = NULL;
}

Coeffs_Basic::~Coeffs_Basic()
{
	Free();
}

void Coeffs_Basic::Init(const unsigned int numLines[3])
{
	Coeffs_Basic::Free();
	unsigned int lines[3] = {numLines[0], numLines[1], numLines[2]};
	vv = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("vv", lines);
	vi = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("vi", lines);
	iv = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("iv", lines);
	ii = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("ii", lines);
}

void Coeffs_Basic::Free()
{
	delete vv;
	delete vi;
	delete iv;
	delete ii;
	vv = NULL;
	vi = NULL;
	iv = NULL;
	ii = NULL;
}

// ----------------------------------------------------------------------------

Coeffs_EC::Coeffs_EC()
{
	m_Lines[0] = m_Lines[1] = m_Lines[2] = 0;
	m_dT = 0;
	m_Op = NULL;
}

Coeffs_EC::~Coeffs_EC()
{
	Free();
}

void Coeffs_EC::Init(const unsigned int numLines[3])
{
	Free();
	for (int n=0; n<3; ++n)
		m_Lines[n] = numLines[n];
	m_Flags.assign((size_t)numLines[0]*numLines[1]*numLines[2], 0);
}

void Coeffs_EC::Free()
{
	std::vector<uint16_t>().swap(m_Flags);
	std::vector<Box>().swap(m_Boxes);
	std::unordered_map<size_t, size_t>().swap(m_MapIndex);
	std::vector<std::array<float,12> >().swap(m_MapValues);
	m_Op = NULL;
}

void Coeffs_EC::ShowStat(std::ostream& ostr) const
{
	size_t box = 0;
	for (const Box& b : m_Boxes)
		box += (size_t)b.lines[0]*b.lines[1]*b.lines[2];
	ostr << "Coefficients\t\t: computed from the circuit values; stored for " << box << " nodes in boxes (UPML), " << m_MapValues.size() << " in a map" << endl;
}

void Coeffs_EC::SetEC(const Operator* op, double dT)
{
	m_Op = op;
	m_dT = dT;
}

static inline void Coeffs_FromEC_Fast(double C, double G, double dT, FDTD_FLOAT& self, FDTD_FLOAT& curl)
{
	if (C>0)
	{
		if (G==0.0)
		{
			self = 1.0f;
			curl = (FDTD_FLOAT)(dT/C);
			return;
		}
		const double half = dT*G/2.0/C;
		const double denom = 1.0 + half;
		self = (FDTD_FLOAT)((1.0 - half)/denom);
		curl = (FDTD_FLOAT)((dT/C)/denom);
	}
	else
	{
		self = 0;
		curl = 0;
	}
}

void Coeffs_EC::ComputePair(int f, unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT& self, FDTD_FLOAT& curl) const
{
	const unsigned int pos[3] = {x, y, z};
	FDTD_FLOAT a, b;
	m_Op->GetECPair(f, n, pos, a, b);
	Coeffs_FromEC_Fast(a, b, m_dT, self, curl);
}

FDTD_FLOAT Coeffs_EC::Compute(int k, unsigned int x, unsigned int y, unsigned int z) const
{
	FDTD_FLOAT self, curl;
	ComputePair((k&3)>>1, k>>2, x, y, z, self, curl);
	return (k&1) ? curl : self;
}

void Coeffs_EC::ReserveBox(const unsigned int start[3], const unsigned int lines[3])
{
	// the box index has 3 bits in the flags: beyond MAX_BOXES the nodes go to the map (a UPML has at most 6 regions)
	if (m_Boxes.size()>=MAX_BOXES)
		return;
	Box b;
	size_t nodes = 1;
	for (int n=0; n<3; ++n)
	{
		if (start[n]+lines[n]>m_Lines[n])
			throw std::out_of_range("Coeffs_EC::ReserveBox: the box exceeds the mesh");
		b.start[n] = start[n];
		b.lines[n] = lines[n];
		nodes *= lines[n];
	}
	if (nodes==0)
		return;
	b.values = NewZeroedFloats(12*nodes);
	m_Boxes.push_back(std::move(b));
}

Coeffs_EC::OwnRef Coeffs_EC::Own(size_t i, unsigned int x, unsigned int y, unsigned int z) const
{
	const unsigned int box = m_Flags[i]>>BOX_SHIFT;
	if (box==0)
		return OwnRef{const_cast<float*>(m_MapValues[m_MapIndex.at(i)].data()), 1};
	const Box& b = m_Boxes[box-1];
	return OwnRef{&b.values[b.First(x, y, z)], b.lines[2]};
}

Coeffs_EC::OwnRef Coeffs_EC::MakeOwn(size_t i, unsigned int x, unsigned int y, unsigned int z)
{
	const uint16_t oldFlags = m_Flags[i];
	OwnRef own = {NULL, 1};
	uint16_t newFlags = OWN;
	for (size_t n=0; n<m_Boxes.size(); ++n)
	{
		Box& b = m_Boxes[n];
		const unsigned int dx = x - b.start[0];
		const unsigned int dy = y - b.start[1];
		const unsigned int dz = z - b.start[2];
		if ((dx<b.lines[0]) && (dy<b.lines[1]) && (dz<b.lines[2]))
		{
			newFlags = OWN | (uint16_t)((n+1)<<BOX_SHIFT);
			own = OwnRef{&b.values[b.First(x, y, z)], b.lines[2]};
			break;
		}
	}
	if (own.first==NULL)
	{
		// the map is not locked: a single thread only (the class doc)
		m_MapIndex[i] = m_MapValues.size();
		m_MapValues.emplace_back();
		own.first = m_MapValues.back().data();
	}
	const unsigned int pos[3] = {x, y, z};
	for (unsigned int n=0; n<3; ++n)
		for (int f=0; f<2; ++f)
		{
			const int k = 4*n + 2*f;
			const uint16_t zmask = (oldFlags>>k) & 3u;
			if (zmask==3u)
			{
				own[k] = 0;
				own[k+1] = 0;
			}
			else
			{
				FDTD_FLOAT a, b;
				m_Op->GetECPair(f, n, pos, a, b);
				Coeffs_FromEC_Fast(a, b, m_dT, own[k], own[k+1]);
				if (zmask & 1u)
					own[k] = 0;
				if (zmask & 2u)
					own[k+1] = 0;
			}
		}
	m_Flags[i] = newFlags;
	return own;
}

void Coeffs_EC::GetPair(int f, unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT& self, FDTD_FLOAT& curl) const
{
	const size_t i = Index(x, y, z);
	const uint16_t flags = m_Flags[i];
	const int k = 4*n + 2*f;
	if (flags & OWN)
	{
		const OwnRef own = Own(i, x, y, z);
		self = own[k];
		curl = own[k+1];
		return;
	}
	if (flags==0)
	{
		const unsigned int pos[3] = {x, y, z};
		FDTD_FLOAT a, b;
		m_Op->GetECPair(f, n, pos, a, b);
		Coeffs_FromEC_Fast(a, b, m_dT, self, curl);
		return;
	}
	const uint16_t zmask = (flags>>k) & 3u;
	if (zmask==3u)
	{
		self = 0;
		curl = 0;
		return;
	}
	const unsigned int pos[3] = {x, y, z};
	FDTD_FLOAT a, b;
	m_Op->GetECPair(f, n, pos, a, b);
	Coeffs_FromEC_Fast(a, b, m_dT, self, curl);
	if (zmask & 1u)
		self = 0;
	if (zmask & 2u)
		curl = 0;
}

namespace
{
//! Operator::GetECPair() and Coeffs_FromEC_Fast() of \a count nodes of one material (\a v0, \a v1), in the same order of operations: \a area times \a areaZ[z] over \a delta or \a deltaZ[z]
template <bool DELTA_Z, bool LOSSY>
void LineFromEC(double v0, double v1, double area, const double* __restrict areaZ, double delta, const double* __restrict deltaZ, double dT,
                size_t count, float* __restrict self, float* __restrict curl)
{
	for (size_t z=0; z<count; ++z)
	{
		const double A = DELTA_Z ? area : area*areaZ[z];
		const double d = DELTA_Z ? deltaZ[z] : delta;
		const double C = (d==0) ? 0.0 : (double)(float)(v0*A/d);
		if (LOSSY)
		{
			const double G = (d==0) ? 0.0 : (double)(float)(v1*A/d);
			const double half = dT*G/2.0/C;
			const double denom = 1.0 + half;
			const float s = (float)((1.0 - half)/denom), c = (float)((dT/C)/denom);
			self[z] = (C>0) ? s : 0.0f;
			curl[z] = (C>0) ? c : 0.0f;
		}
		else
		{
			const float c = (float)(dT/C);
			self[z] = (C>0) ? 1.0f : 0.0f;
			curl[z] = (C>0) ? c : 0.0f;
		}
	}
}
}

void Coeffs_EC::GetLine(const EC_Lines& ec, int f, unsigned int x, unsigned int y, unsigned int count, size_t stride, float* out) const
{
	ReadLine(ec, f, x, y, 0, count, stride, 2*stride, out);
}

float* Coeffs_EC::InitBoxLine(const EC_Lines& ec, unsigned int x, unsigned int y, unsigned int z0, unsigned int count)
{
	if (m_Boxes.empty())
		return NULL;
	Box& box = m_Boxes.back();
	if (x-box.start[0]>=box.lines[0] || y-box.start[1]>=box.lines[1] || z0!=box.start[2] || count!=box.lines[2])
		return NULL;
	// Both reads see the old flags, including any prior overrides.
	float* out = &box.values[box.First(x, y, z0)];
	const size_t stride = count;
	for (int f=0; f<2; ++f)
		ReadLine(ec, f, x, y, z0, count, stride, 4*stride, out + 2*f*stride);
	std::fill_n(m_Flags.data()+Index(x,y,z0), count, (uint16_t)(OWN | (m_Boxes.size()<<BOX_SHIFT)));
	return out;
}

void Coeffs_EC::ReadLine(const EC_Lines& ec, int f, unsigned int x, unsigned int y, unsigned int z0,
                         unsigned int count, size_t stride, size_t componentStride, float* out) const
{
	const size_t i = Index(x, y, z0);
	const uint16_t* flags = m_Flags.data() + i;
	const bool table = (ec.table!=NULL) && (x>=ec.zeroLines);
	for (unsigned int z=0; z<count; )
	{
		const uint16_t fl = flags[z];
		unsigned int z1 = z+1;
		if ((fl & OWN) && ((fl>>BOX_SHIFT)!=0))
		{
			while ((z1<count) && (flags[z1]==fl))
				++z1;
			const OwnRef own = Own(i+z, x, y, z0+z);
			for (int n=0; n<3; ++n)
				for (int c=0; c<2; ++c)
					std::memmove(out + n*componentStride + c*stride + z, &own[4*n + 2*f + c], (z1-z)*sizeof(float));
			z = z1;
			continue;
		}
		const EC_Table::Entry* e = (table && (fl==0)) ? &(*ec.table)[ec.index[i+z]] : NULL;
		if (e && (e->abs_mask==0))
		{
			while ((z1<count) && (flags[z1]==0) && (ec.index[i+z1]==ec.index[i+z]))
				++z1;
			const double* const* L = ec.length[f];     // the edges
			const double* const* W = ec.length[1-f];   // across them
			for (int n=0; n<3; ++n)
			{
				float *self = out + n*componentStride + z, *curl = self + stride;
				const double v0 = e->v[4*n + 2*f], v1 = e->v[4*n + 2*f + 1];
				const size_t len = z1-z;
				if (n==2)
				{
					const double area = W[0][x]*W[1][y];
					if (v1==0)
						LineFromEC<true, false>(v0, v1, area, NULL, 0, L[2]+z0+z, m_dT, len, self, curl);
					else
						LineFromEC<true, true>(v0, v1, area, NULL, 0, L[2]+z0+z, m_dT, len, self, curl);
				}
				else
				{
					const double area = (n==0) ? W[1][y] : W[0][x], delta = (n==0) ? L[0][x] : L[1][y];
					if (v1==0)
						LineFromEC<false, false>(v0, v1, area, W[2]+z0+z, delta, NULL, m_dT, len, self, curl);
					else
						LineFromEC<false, true>(v0, v1, area, W[2]+z0+z, delta, NULL, m_dT, len, self, curl);
				}
			}
			z = z1;
			continue;
		}
		for (int n=0; n<3; ++n)
			GetPair(f, n, x, y, z0+z, out[n*componentStride + z], out[n*componentStride + stride + z]);
		++z;
	}
}

void Coeffs_EC::Set(int k, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value)
{
	const size_t i = Index(x, y, z);
	const uint16_t f = m_Flags[i];
	if (f & OWN)
		Own(i, x, y, z)[k] = value;
	else if (value==0)
		m_Flags[i] = f | (1u<<k);
	else
		MakeOwn(i, x, y, z)[k] = value;
}

void Coeffs_EC::Reset(int n, unsigned int x, unsigned int y, unsigned int z)
{
	const size_t i = Index(x, y, z);
	if (m_Flags[i] & OWN)
	{
		const OwnRef own = Own(i, x, y, z);
		for (int f=0; f<2; ++f)
			ComputePair(f, n, x, y, z, own[4*n+2*f], own[4*n+2*f+1]);
	}
	else
		m_Flags[i] &= ~(uint16_t)(0xF<<(4*n));
}

void Coeffs_EC::Freeze(unsigned int x, unsigned int y, unsigned int z)
{
	const size_t i = Index(x, y, z);
	if (!(m_Flags[i] & OWN))
		MakeOwn(i, x, y, z);
}

// ----------------------------------------------------------------------------

//! the 24 f4vector coefficients of one node, the key for finding identical ones (Coeffs_SSE_Compressed::Finalize)
class SSE_coeff
{
public:
	SSE_coeff( f4vector vv[3], f4vector vi[3], f4vector iv[3], f4vector ii[3] );
	bool operator==( const SSE_coeff& ) const;
	bool operator!=( const SSE_coeff& ) const;
	bool operator<( const SSE_coeff& ) const;
	void print( std::ostream& stream ) const;
protected:
	f4vector m_vv[3];
	f4vector m_vi[3];
	f4vector m_iv[3];
	f4vector m_ii[3];
};

Coeffs_SSE_Compressed::Coeffs_SSE_Compressed() : Coeffs_Basic()
{
	numVectors = 0;
	use_compression = false;
	m_numLines[0] = m_numLines[1] = m_numLines[2] = 0;
}

Coeffs_SSE_Compressed::~Coeffs_SSE_Compressed()
{
	ClearCompressed();
}

void Coeffs_SSE_Compressed::ClearCompressed()
{
	use_compression = false;
	for (int n=0; n<3; n++)
	{
		f4_vv_Compressed[n].clear();
		f4_vi_Compressed[n].clear();
		f4_iv_Compressed[n].clear();
		f4_ii_Compressed[n].clear();
	}
}

void Coeffs_SSE_Compressed::Init(const unsigned int numLines[3])
{
	ClearCompressed();
	index.Reset();
	Coeffs_Basic::Init(numLines);
	for (int n=0; n<3; ++n)
		m_numLines[n] = numLines[n];
	numVectors = ceil((double)numLines[2]/4.0);
}

void Coeffs_SSE_Compressed::Free()
{
	ClearCompressed();
	index.Reset();
	Coeffs_Basic::Free();
}

void Coeffs_SSE_Compressed::ThrowCompressed()
{
	throw std::logic_error("Coeffs_SSE_Compressed: the coefficients are compressed, a Set function would change all nodes sharing the set");
}

void Coeffs_SSE_Compressed::ShowStat(std::ostream& ostr) const
{
	ostr << "SSE compression enabled\t: " << (use_compression?"yes":"no") << endl;
	ostr << "Unique SSE operators\t: " << f4_vv_Compressed->size() << endl;
	ostr << "-----------------------------------" << endl;
}

void Coeffs_SSE_Compressed::Finalize()
{
	use_compression = false;

	if (g_settings.GetVerboseLevel()>0)
		cout << "Compressing the FDTD operator... this may take a while..." << endl;

	unsigned int idx_lines[3] = {m_numLines[0], m_numLines[1], numVectors};
	index.Init("Op_index", idx_lines);

	// the coefficients of the four z-lines z+k*numVectors in lane k, lanes beyond the last line 0
	ArrayLib::ArrayNIJK<FDTD_FLOAT>* full[4] = {vv, vi, iv, ii};
	auto gather = [&](int c, int n, const unsigned int pos[3])
	{
		f4vector f;
		for (unsigned int k=0; k<4; ++k)
		{
			unsigned int z = pos[2] + k*numVectors;
			f.f[k] = (z<m_numLines[2]) ? (*full[c])(n, pos[0], pos[1], z) : 0;
		}
		return f;
	};

	std::map<SSE_coeff,unsigned int> lookUpMap;

	unsigned int pos[3];
	for (pos[0]=0; pos[0]<m_numLines[0]; ++pos[0])
	{
		for (pos[1]=0; pos[1]<m_numLines[1]; ++pos[1])
		{
			for (pos[2]=0; pos[2]<numVectors; ++pos[2])
			{
				f4vector vv4[3] = { gather(0, 0, pos), gather(0, 1, pos), gather(0, 2, pos) };
				f4vector vi4[3] = { gather(1, 0, pos), gather(1, 1, pos), gather(1, 2, pos) };
				f4vector iv4[3] = { gather(2, 0, pos), gather(2, 1, pos), gather(2, 2, pos) };
				f4vector ii4[3] = { gather(3, 0, pos), gather(3, 1, pos), gather(3, 2, pos) };
				SSE_coeff c( vv4, vi4, iv4, ii4 );

				std::map<SSE_coeff,unsigned int>::iterator it;
				it = lookUpMap.find(c);
				if (it == lookUpMap.end())
				{
					// not found -> insert
					unsigned int idx = f4_vv_Compressed[0].size();
					for (int n=0; n<3; n++)
					{
						f4_vv_Compressed[n].push_back( vv4[n] );
						f4_vi_Compressed[n].push_back( vi4[n] );
						f4_iv_Compressed[n].push_back( iv4[n] );
						f4_ii_Compressed[n].push_back( ii4[n] );
					}
					lookUpMap[c] = idx;
					index(pos[0], pos[1], pos[2]) = idx;
				}
				else
				{
					// this operator is already in the list
					index(pos[0], pos[1], pos[2]) = (*it).second;
				}
			}
		}
	}

	Coeffs_Basic::Free();
	use_compression = true;
}

// ----------------------------------------------------------------------------

SSE_coeff::SSE_coeff( f4vector vv[3], f4vector vi[3], f4vector iv[3], f4vector ii[3] )
{
	for (int n=0; n<3; n++)
	{
		m_vv[n] = vv[n];
		m_vi[n] = vi[n];
		m_iv[n] = iv[n];
		m_ii[n] = ii[n];
	}
}

bool SSE_coeff::operator==( const SSE_coeff& other ) const
{
	for (int n=0; n<3; n++)
	{
		if (memcmp( &(m_vv[n]), &(other.m_vv[n]), sizeof(f4vector) ) != 0) return false;
		if (memcmp( &(m_vi[n]), &(other.m_vi[n]), sizeof(f4vector) ) != 0) return false;
		if (memcmp( &(m_iv[n]), &(other.m_iv[n]), sizeof(f4vector) ) != 0) return false;
		if (memcmp( &(m_ii[n]), &(other.m_ii[n]), sizeof(f4vector) ) != 0) return false;
	}
	return true;
}
bool SSE_coeff::operator!=( const SSE_coeff& other ) const
{
	return !(*this == other);
}
bool SSE_coeff::operator<( const SSE_coeff& other ) const
{
	for (int n=0; n<3; n++)
	{
		for (int c=0; c<4; c++)
		{
			if (m_vv[n].f[c] > other.m_vv[n].f[c]) return false;
			if (m_vv[n].f[c] < other.m_vv[n].f[c]) return true;
			if (m_vi[n].f[c] > other.m_vi[n].f[c]) return false;
			if (m_vi[n].f[c] < other.m_vi[n].f[c]) return true;
			if (m_iv[n].f[c] > other.m_iv[n].f[c]) return false;
			if (m_iv[n].f[c] < other.m_iv[n].f[c]) return true;
			if (m_ii[n].f[c] > other.m_ii[n].f[c]) return false;
			if (m_ii[n].f[c] < other.m_ii[n].f[c]) return true;
		}
	}
	return false;
}

void SSE_coeff::print( std::ostream& stream ) const
{
	stream << "SSE_coeff: (" << endl;
	for (int n=0; n<3; n++)
	{
		stream << "n=" << n << ":" << endl;
		stream << "vv=";
		for (int c=0; c<4; c++)
			stream << m_vv[n].f[c] << " ";
		stream << endl << "vi=";
		for (int c=0; c<4; c++)
			stream << m_vi[n].f[c] << " ";
		stream << endl << "iv=";
		for (int c=0; c<4; c++)
			stream << m_iv[n].f[c] << " ";
		stream << endl << "ii=";
		for (int c=0; c<4; c++)
			stream << m_ii[n].f[c] << " ";
		stream << endl;
	}
	stream << ")" << endl;
}
