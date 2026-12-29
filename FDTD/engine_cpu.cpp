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
#include "engine_cpu.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <utility>
#ifdef OPENEMS_CPU_AVX2
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>   // __cpuid(), __cpuidex(), _xgetbv()
#else
#include <cpuid.h>    // GCC and Clang, clang-cl too
#endif
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sched.h>    // sched_getaffinity()
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "tools/global.h"
#include "tools/useful.h"
#include "extensions/engine_extension.h"
#include "extensions/engine_ext_absorbing_bc.h"
#include "extensions/operator_ext_absorbing_bc.h"
#include "extensions/operator_ext_cylinder.h"

using std::cout;
using std::endl;

static const char AXIS_LETTER[3] = {'I', 'J', 'K'};

Engine_CPU* Engine_CPU::New(const Operator* op, unsigned int numThreads, const std::function<void()>& modelBuilt)
{
	cout << "Create FDTD engine (" << GetTypeName(CPU) << ")" << endl;
	Engine_CPU* e = new Engine_CPU(op);
	e->SetNumThreads(numThreads);
	e->m_ModelBuilt = modelBuilt;
	e->Init();
	return e;
}

Engine_CPU::Engine_CPU(const Operator* op) : Engine(op)
{
	m_type = CPU;
	m_FastAxis = 2;
	m_GatherBudget = 0;
	m_SplitAxis = 0;
	m_MidAxis = 1;
	m_Layout = "NIJK";
}

Engine_CPU::~Engine_CPU()
{
	Reset();
}

void Engine_CPU::Init()
{
	// OPENEMS_CPU_INERT=0: update the inert currents too
	const char* inert = std::getenv("OPENEMS_CPU_INERT");
	m_Model.reset(new CellModel(Op));
	m_Model->Analyse(!(inert && (std::string(inert)=="0")));
	ChooseLayout();
	m_Model->Build(m_FastAxis, m_SplitAxis, m_MidAxis);
	if (Op->GetDebugFlags() & Operator::debugOperator)
		m_Model->Dump("cellmodel_dump");
	// the runs hold the coefficients now: the operator's go before the fields come
	if (m_ModelBuilt)
	{
		m_ModelBuilt();
		m_ModelBuilt = nullptr;
	}
	Engine::Init();   // the fields in m_Layout (GetFieldLayout()), the extensions
	m_Model->DropFused(m_Eng_exts);
	m_Model->FreeFused();
	for (int f=0; f<2; ++f)
		for (int n=0; n<3; ++n)
		{
			m_State[f][n].assign(m_Model->Component(f, n).state, 0);
			const std::vector<double>& g = m_Model->G(f, n, m_FastAxis);
			m_Gf[f][n].assign(g.begin(), g.end());
		}
	m_GatherBudget = volt_ptr->bytes() + curr_ptr->bytes();
	for (int f=0; f<2; ++f)
		for (int n=0; n<3; ++n)
			m_GatherBudget += m_State[f][n].size()*sizeof(float);
	m_GatherBudget = std::max(m_GatherBudget, (size_t)256<<20);
	InitKernels();
}

void Engine_CPU::Reset()
{
	Engine::Reset();
	m_Model.reset();
	for (int f=0; f<2; ++f)
	{
		m_State[f][0].clear(); m_State[f][1].clear(); m_State[f][2].clear();
		m_Gf[f][0].clear(); m_Gf[f][1].clear(); m_Gf[f][2].clear();
		m_FastLines[f].clear();
	}
}

void Engine_CPU::ChooseLayout()
{
	// the box plans: a closed alpha mesh couples the first and the last alpha plane (Engine_Ext_Cylinder),
	// a local absorber its sheet and the next line along its normal within a half step; as the fast
	// axis, which every box spans, the blocked plans can run them (BuildBlockedPlans())
	bool alpha = false;
	int normal = -1;
	for (size_t n=0; n<Op->GetNumberOfExtentions(); ++n)
	{
		const Operator_Extension* e = Op->GetExtension(n);
		const Operator_Ext_Cylinder* cyl = dynamic_cast<const Operator_Ext_Cylinder*>(e);
		if (cyl && cyl->ClosedAlpha())
			alpha = true;
		const Operator_Ext_Absorbing_BC* abc = dynamic_cast<const Operator_Ext_Absorbing_BC*>(e);
		if (abc && (normal<0))
			normal = abc->GetNormalAxis();
		else if (abc && (normal!=abc->GetNormalAxis()))
			normal = 3;   // several: no blocking
	}
	int fast = -1;
	if (alpha)
		fast = 1;
	else if ((normal>=0) && (normal<3))   // the cylinder's alpha first: its box hooks need it
		fast = normal;
	const char* env = std::getenv("OPENEMS_CPU_FAST_AXIS");
	if (env && env[0])
	{
		const char c = env[0];
		if ((c>='x') && (c<='z'))
			fast = c-'x';
		else
			throw std::invalid_argument("Engine_CPU: OPENEMS_CPU_FAST_AXIS must be x, y or z");
	}
	// else the model's: a scan of its cells, only when the axis is not given
	m_FastAxis = (fast>=0) ? fast : m_Model->RecommendFastAxis();

	// the threads split the slow axis with more lines
	const int a1 = (m_FastAxis+1)%3, a2 = (m_FastAxis+2)%3;
	m_SplitAxis = (numLines[a1]>=numLines[a2]) ? a1 : a2;
	m_MidAxis = 3 - m_FastAxis - m_SplitAxis;
	m_Layout = std::string("N") + AXIS_LETTER[m_SplitAxis] + AXIS_LETTER[m_MidAxis] + AXIS_LETTER[m_FastAxis];
	if (g_settings.GetVerboseLevel()>0)
		cout << "Engine_CPU: fast axis " << (char)('x'+m_FastAxis) << ", layout " << m_Layout << endl;
}

// ----------------------------------------------------------------------------
// the kernels are in engine_cpu_kernels.inc, compiled per instruction set

#ifdef OPENEMS_CPU_AVX2
// AVX2 and FMA, and the AVX registers saved by the system: from CPUID and XGETBV directly.
// __builtin_cpu_supports() needs __cpu_model of the compiler runtime, which e.g. clang
// on Windows does not link (x86-64 only, see CMakeLists.txt)
static bool CpuHasAVX2FMA()
{
	unsigned int b, c;   // CPUID leaf 1 ECX, leaf 7 EBX
	unsigned long long xcr0;
#if defined(_MSC_VER) && !defined(__clang__)
	int r[4];
	__cpuid(r, 0);
	if (r[0]<7)
		return false;
	__cpuid(r, 1);
	c = (unsigned int)r[2];
	if (!((c>>27) & 1))   // OSXSAVE: XGETBV available
		return false;
	xcr0 = _xgetbv(0);
	__cpuidex(r, 7, 0);
	b = (unsigned int)r[1];
#else
	unsigned int a, d, c7;
	if (!__get_cpuid(1, &a, &b, &c, &d))
		return false;
	if (!((c>>27) & 1))   // OSXSAVE: XGETBV available
		return false;
	unsigned int lo, hi;
	__asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
	xcr0 = ((unsigned long long)hi<<32) | lo;
	if (!__get_cpuid_count(7, 0, &a, &b, &c7, &d))   // c keeps leaf 1
		return false;
#endif
	const bool fma = (c>>12) & 1, avx = (c>>28) & 1;
	return fma && avx && ((xcr0 & 6)==6)   // the SSE and the AVX state saved
	       && ((b>>5) & 1);                // AVX2
}
#endif

void Engine_CPU::InitKernels()
{
	Engine_CPU_Kernel& k = m_Kernel;
	k.F = m_FastAxis;
	k.S = m_SplitAxis;
	k.M = m_MidAxis;
	for (int a=0; a<3; ++a)
	{
		k.numLines[a] = numLines[a];
		k.s[a] = volt_ptr->stride(1+a);
	}
	k.sN = volt_ptr->stride(0);
	k.field[0] = volt_ptr->data();
	k.field[1] = curr_ptr->data();
	for (int f=0; f<2; ++f)
	{
		bool uniAll = true;
		for (int n=0; n<3; ++n)
		{
			Engine_CPU_Kernel::Component& c = k.comp[f][n];
			const CellModel_Component& mc = m_Model->Component(f, n);
			c.runs = mc.runs.data();
			c.first = mc.first.data();
			c.sets = mc.sets.data();
			c.state = m_State[f][n].data();
			c.poles = mc.poles.data();
			for (int q=0; q<5; ++q)
				c.profile[q] = mc.profile[q].data();
			c.gf = m_Gf[f][n].data();
			c.gS = m_Model->G(f, n, m_SplitAxis).data();
			c.gM = m_Model->G(f, n, m_MidAxis).data();
			bool uni = !m_Gf[f][n].empty();
			const float g0 = uni ? m_Gf[f][n][0] : 1.0f;
			for (size_t i=1; i<m_Gf[f][n].size() && uni; ++i)
				if (m_Gf[f][n][i] != g0)
					uni = false;
			c.gfUniform = uni;
			c.gfConst = g0;
			uniAll = uniAll && uni;
		}
		k.gfUniformAll[f] = uniAll;
		// Precompute per-line fused 3-component fast-path descriptors in parallel
		const size_t nS = numLines[m_SplitAxis], nM = numLines[m_MidAxis];
		const size_t totalLines = nS * nM;
		m_FastLines[f].assign(totalLines, Engine_CPU_Kernel::FastLine{{0,0,0}, {1,1,1}, 0, 0, 0, {0,0,0}});
		const unsigned int nt = SetupThreads();
		ParallelFor(nS, nt, [&](unsigned int, size_t s0, size_t s1) {
			for (size_t s = s0; s < s1; ++s)
			{
				for (size_t m = 0; m < nM; ++m)
				{
					const size_t line = s * nM + m;
					// Find longest LOSSLESS/LOSSY run in component 0, then intersect with matching runs in 1 and 2
					const Engine_CPU_Kernel::Component& c0 = k.comp[f][0];
					const CellModel_Run* bestR0 = nullptr;
					uint32_t bestLen0 = 0;
					for (uint64_t i = c0.first[line]; i < c0.first[line+1]; ++i)
					{
						const CellModel_Run& r = c0.runs[i];
						const CellModel_Set::Class cls = c0.sets[r.set].cls;
						if ((cls == CellModel_Set::LOSSLESS || cls == CellModel_Set::LOSSY) && (r.stop - r.start > bestLen0))
						{
							bestR0 = &r;
							bestLen0 = r.stop - r.start;
						}
					}
					if (!bestR0 || bestLen0 < 16)
						continue;
					uint32_t k0 = bestR0->start, k1 = bestR0->stop;
					if (f == 0 && k0 == 0) k0 = 1; // keep k=0 boundary exact in run fallback
					const CellModel_Set* sets[3] = { &c0.sets[bestR0->set], nullptr, nullptr };
					bool ok = (k1 > k0 + 15);
					for (int n = 1; n < 3 && ok; ++n)
					{
						const Engine_CPU_Kernel::Component& cn = k.comp[f][n];
						const CellModel_Run* bestRn = nullptr;
						uint32_t bestOv = 0;
						for (uint64_t i = cn.first[line]; i < cn.first[line+1]; ++i)
						{
							const CellModel_Run& r = cn.runs[i];
							const CellModel_Set::Class cls = cn.sets[r.set].cls;
							if (cls != CellModel_Set::LOSSLESS && cls != CellModel_Set::LOSSY)
								continue;
							const uint32_t o0 = std::max(k0, r.start);
							const uint32_t o1 = std::min(k1, r.stop);
							if (o1 > o0 && (o1 - o0) > bestOv)
							{
								bestOv = o1 - o0;
								bestRn = &r;
							}
						}
						if (!bestRn || bestOv < 16) { ok = false; break; }
						k0 = std::max(k0, bestRn->start);
						k1 = std::min(k1, bestRn->stop);
						sets[n] = &cn.sets[bestRn->set];
					}
					if (!ok || k1 < k0 + 16)
						continue;
					Engine_CPU_Kernel::FastLine fl;
					fl.k0 = k0; fl.k1 = k1;
					bool allLossless = true;
					for (int n = 0; n < 3; ++n)
					{
						const Engine_CPU_Kernel::Component& cn = k.comp[f][n];
						const double slow = cn.gS[s] * cn.gM[m];
						const float a = (float)(sets[n]->m * slow);
						fl.a[n] = cn.gfUniform ? (a * cn.gfConst) : a;
						fl.vv[n] = (sets[n]->cls == CellModel_Set::LOSSLESS) ? 1.0f : sets[n]->vv;
						if (sets[n]->cls != CellModel_Set::LOSSLESS)
							allLossless = false;
					}
					fl.cls = allLossless ? 1 : 2;
					fl.pad[0] = fl.pad[1] = fl.pad[2] = 0;
					m_FastLines[f][line] = fl;
				}
			}
		});
		k.fastLines[f] = m_FastLines[f].data();
	}

	// the instruction set: AVX2 and FMA if the CPU has both (OPENEMS_CPU_ISA=generic overrides)
	m_ISA = "generic";
	m_UpdateVoltages = Engine_CPU_Generic::UpdateVoltages;
	m_UpdateCurrents = Engine_CPU_Generic::UpdateCurrents;
	const char* env = std::getenv("OPENEMS_CPU_ISA");
	const std::string want = env ? env : "";
	if ((want!="") && (want!="generic") && (want!="avx2"))
		throw std::invalid_argument("Engine_CPU: OPENEMS_CPU_ISA must be generic or avx2");
#ifdef OPENEMS_CPU_AVX2
	if (want!="generic")
	{
		if (CpuHasAVX2FMA())
		{
			m_ISA = "avx2";
			m_UpdateVoltages = Engine_CPU_AVX2::UpdateVoltages;
			m_UpdateCurrents = Engine_CPU_AVX2::UpdateCurrents;
		}
		else if (want=="avx2")
			throw std::runtime_error("Engine_CPU: OPENEMS_CPU_ISA=avx2, but the CPU lacks AVX2 or FMA");
	}
#else
	if (want=="avx2")
		throw std::runtime_error("Engine_CPU: OPENEMS_CPU_ISA=avx2, but this build has no AVX2 kernels");
#endif
	if (g_settings.GetVerboseLevel()>0)
		cout << "Engine_CPU: kernels for " << m_ISA << endl;
}

#if defined(__linux__)
// the distinct caches of \a level of the CPUs this process may run on (shared_cpu_list in sysfs), 0 if it does not say
// (other systems: 1)
static unsigned int CacheInstancesSysfs(int level)
{
	cpu_set_t set;
	if (sched_getaffinity(0, sizeof(set), &set)!=0)
		return 1;
	std::set<std::string> distinct;
	for (int cpu=0; cpu<CPU_SETSIZE; ++cpu)
	{
		if (!CPU_ISSET(cpu, &set))
			continue;
		for (int index=0; index<8; ++index)
		{
			const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index" + std::to_string(index) + "/";
			std::ifstream fl(dir + "level"), ft(dir + "type"), fs(dir + "shared_cpu_list");
			int l = 0;
			std::string type, cpus;
			if ((fl >> l) && (ft >> type) && (fs >> cpus) && (l==level) && (type!="Instruction"))
			{
				distinct.insert(cpus);
				break;
			}
		}
	}
	return distinct.size();
}
#else
static unsigned int CacheInstancesSysfs(int) {return 1;}
#endif

// the bytes of one last level cache, where they come from, and how many such caches the machine has (\a instances,
// e.g. one per CCD of a Zen CPU or per socket); 32 MiB and one if the system does not say
static size_t CacheBytes(std::string& source, unsigned int& instances)
{
	instances = 1;
#if defined(_WIN32)
	// the largest cache of the highest level
	DWORD len = 0;
	GetLogicalProcessorInformationEx(RelationCache, NULL, &len);
	if (len>0)
	{
		std::vector<char> buf(len);
		SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* info = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)buf.data();
		if (GetLogicalProcessorInformationEx(RelationCache, info, &len))
		{
			int level = 0;
			size_t bytes = 0;
			for (DWORD off=0; off<len; )
			{
				const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf.data()+off);
				if ((e->Relationship==RelationCache) && (e->Cache.Type!=CacheInstruction))
				{
					const int l = e->Cache.Level;
					if ((l>level) || ((l==level) && (e->Cache.CacheSize>bytes)))
					{
						level = l;
						bytes = e->Cache.CacheSize;
					}
				}
				off += e->Size;
			}
			if (bytes>0)
			{
				unsigned int count = 0;   // the caches of that level, each an entry with its processors
				for (DWORD off=0; off<len; )
				{
					const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf.data()+off);
					if ((e->Relationship==RelationCache) && (e->Cache.Type!=CacheInstruction) && (e->Cache.Level==level))
						++count;
					off += e->Size;
				}
				instances = std::max(count, 1u);
				source = "L" + std::to_string(level) + " (Windows)";
				return bytes;
			}
		}
	}
#elif defined(__APPLE__)
	// Intel Mac: L3; Apple silicon: sum L2 across all perflevel clusters (e.g. M5 Max: 16 MiB Super + 2x8 MiB Perf = 32 MiB)
	{
		int64_t l3 = 0;
		size_t sz = sizeof(l3);
		if ((sysctlbyname("hw.l3cachesize", &l3, &sz, NULL, 0)==0) && (l3>0))
		{
			source = "hw.l3cachesize";
			return (size_t)l3;
		}
		size_t totalBytes = 0;
		unsigned int totalClusters = 0;
		for (int lvl = 0; lvl < 4; ++lvl)
		{
			const std::string pfx = "hw.perflevel" + std::to_string(lvl) + ".";
			int64_t l2 = 0; size_t sl2 = sizeof(l2);
			int cores = 0, perL2 = 0; size_t s1 = sizeof(cores), s2 = sizeof(perL2);
			if ((sysctlbyname((pfx + "l2cachesize").c_str(), &l2, &sl2, NULL, 0)!=0) || (l2<=0))
				continue;
			unsigned int c = 1;
			if ((sysctlbyname((pfx + "physicalcpu").c_str(), &cores, &s1, NULL, 0)==0)
			    && (sysctlbyname((pfx + "cpusperl2").c_str(), &perL2, &s2, NULL, 0)==0) && (cores>0) && (perL2>0))
				c = std::max(1, (cores + perL2 - 1) / perL2);
			totalBytes += (size_t)l2 * c;
			totalClusters += c;
		}
		if (totalBytes > 0 && totalClusters > 0)
		{
			instances = totalClusters;
			source = "Apple Silicon L2 clusters";
			return totalBytes / totalClusters;
		}
		int64_t l2 = 0; sz = sizeof(l2);
		if ((sysctlbyname("hw.l2cachesize", &l2, &sz, NULL, 0)==0) && (l2>0))
		{
			source = "hw.l2cachesize";
			return (size_t)l2;
		}
	}
#else
#ifdef _SC_LEVEL3_CACHE_SIZE
	const long l3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
	if (l3>0)
	{
		source = "L3 (sysconf)";
		instances = std::max(CacheInstancesSysfs(3), 1u);
		return l3;
	}
#endif
	// some systems (e.g. ARM) do not say through sysconf: the cache descriptions of cpu0, the highest level
	size_t best = 0;
	int bestLevel = 0;
	for (int index=0; index<8; ++index)
	{
		const std::string dir = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(index) + "/";
		std::ifstream fl(dir + "level"), ft(dir + "type"), fs(dir + "size");
		int level = 0;
		std::string type, size;
		if (!(fl >> level) || !(ft >> type) || !(fs >> size) || (type=="Instruction") || size.empty())
			continue;
		size_t bytes = std::strtoul(size.c_str(), NULL, 10);
		const char unit = size.back();
		if ((unit=='K') || (unit=='k'))
			bytes <<= 10;
		else if ((unit=='M') || (unit=='m'))
			bytes <<= 20;
		if ((level>bestLevel) && (bytes>0))
		{
			best = bytes;
			bestLevel = level;
		}
	}
	if (best>0)
	{
		source = "L" + std::to_string(bestLevel) + " (sysfs)";
		instances = std::max(CacheInstancesSysfs(bestLevel), 1u);
		return best;
	}
#endif
	source = "assumed, the system does not say";
	return 32u<<20;
}

bool Engine_CPU::BuildBlockedPlans(unsigned int numThreads, Engine_BlockedChoice& choice)
{
	std::vector< std::pair<unsigned int, unsigned int> > tiles;   // OPENEMS_CPU_TBLOCK=k:W,k:W,...
	const bool explicitTile = Engine_TilesFromEnv("OPENEMS_CPU_TBLOCK", tiles);
	std::string why;
	unsigned int k = 0, W = 0;
	if (explicitTile && tiles.empty())
		why = "OPENEMS_CPU_TBLOCK=0";
	else if (m_SubGrid)
		why = "a cylindrical multi-grid";
	bool canSplitF = true;
	for (size_t n=0; n<Op->GetNumberOfExtentions() && why.empty(); ++n)
	{
		// the cylinder's box hooks need boxes that span the closed alpha axis: the fast axis (ChooseLayout()),
		// unless OPENEMS_CPU_FAST_AXIS chose another
		const Operator_Ext_Cylinder* cyl = dynamic_cast<const Operator_Ext_Cylinder*>(Op->GetExtension(n));
		if (cyl && cyl->ClosedAlpha())
		{
			canSplitF = false;
			if (m_FastAxis!=1)
				why = "a closed alpha axis that is not the fast axis";
		}
	}
	for (size_t n=0; n<m_Eng_exts.size() && why.empty(); ++n)
	{
		const Engine_Ext_Absorbing_BC* abc = dynamic_cast<const Engine_Ext_Absorbing_BC*>(m_Eng_exts[n]);
		if (!m_Eng_exts[n]->SupportsBoxes())
			why = "the " + m_Eng_exts[n]->GetExtensionName() + " has no box hooks";
		else if (abc)
		{
			canSplitF = false;
			if (abc->GetNormalAxis()!=m_FastAxis)
				why = "a local absorber not normal to the fast axis";
		}
	}
	if (why.empty() && explicitTile)
	{
		k = tiles[0].first;
		W = tiles[0].second;
	}
	else if (why.empty())
	{
		// each thread takes its own tiles through the timesteps of a block (Engine_BlockedPlan::Tiles()), so a
		// tile has the share of a thread in the cache: the fields, the UPML and ADE state and the runs of its
		// lines (along the fast axis). Square tiles of 2k+1 lines, cores of a full pyramid and the thinnest
		// wedges, up to 8 timesteps (measured on a Ryzen 7 5800X: 8:17 the fastest from 8 to 200 million cells,
		// wider tiles or more timesteps slower; a tile that fills the cache is evicted by the rest)
		size_t runs = 0, state = 0;
		for (int f=0; f<2; ++f)
			for (int n=0; n<3; ++n)
			{
				runs += m_Model->Component(f, n).runs.size();
				state += m_State[f][n].size();
			}
		double ext = 0;   // the per-cell state of the extensions (dispersive materials)
		for (size_t n=0; n<m_Eng_exts.size(); ++n)
			ext += m_Eng_exts[n]->BoxBytes();
		const double lines = (double)numLines[m_SplitAxis]*numLines[m_MidAxis];
		const double fieldBytes = 6*sizeof(FDTD_FLOAT);   // the voltages and currents of a node
		const double lineBytes = numLines[m_FastAxis]*fieldBytes + (sizeof(float)*state + sizeof(CellModel_Run)*runs + ext)/lines;
		// the caches of the fewest the threads span (all at the default threads, all physical cores; with fewer
		// threads the scheduler may spread them wider, the trials try larger tiles)
		std::string source;
		unsigned int instances = 1;
		size_t cache = CacheBytes(source, instances);
		const unsigned int coresPer = std::max(1u, PhysicalCores()/instances);
		const unsigned int spanned = std::min(instances, (numThreads+coresPer-1)/coresPer);
		cache *= spanned;
		source += ", " + std::to_string(spanned) + " of " + std::to_string(instances) + " such caches for " + std::to_string(numThreads) + " threads";
		if (const double mib = Engine_NumberFromEnv("OPENEMS_CPU_CACHE", 0, false))   // to try other cache sizes
		{
			cache = (size_t)(mib*1048576.0);
			source = "OPENEMS_CPU_CACHE";
		}
		if (g_settings.GetVerboseLevel()>0)
			cout << "Engine_CPU: cache " << cache/1048576.0 << " MiB, " << source << "; the model " << lines*lineBytes/1048576.0 << " MiB" << endl;
		const double share = (double)cache/std::max(1u, numThreads);
		k = 8;
		// 5 % over the share still pays (measured at 200 million cells: dispersive 7:15 at 1.03x the share
		// 1073 MC/s, 6:13 886; the PML 8:17 at 1.09x 1305, 7:15 1393)
		while ((k>=2) && ((2*k+1)*(2*k+1)*lineBytes > 1.05*share))
			--k;
		if (k<2)
			why = "the smallest tile is too large for a thread's share of the cache";
		else if (lines*lineBytes < 1.25*cache)   // measured: blocked at 1.3x the cache 15-20% faster, at 1.1x and below slower
			why = "the model fits the cache";
		else
		{
			// two tiles per thread at least: smaller ones on a narrow model (measured, 32x32x2000 cells on 8 threads:
			// 3:7 in 4x4 tiles 1521 MC/s, 4:9 in 3x3 1464, the flat sweep 941)
			while ((k>=2) && (Engine_BlockedPlan::TileCount(numLines[m_SplitAxis], 2*k+1)*Engine_BlockedPlan::TileCount(numLines[m_MidAxis], 2*k+1) < 2*numThreads))
				--k;
			if (k<2)
				why = "too few tiles for the threads";
		}
		W = 2*k+1;
	}
	if (!why.empty())
	{
		if (g_settings.GetVerboseLevel()>0)
			cout << "Engine_CPU: no temporal blocking: " << why << endl;
		return false;
	}
	for (size_t n=0; n<m_Eng_exts.size(); ++n)
		m_Eng_exts[n]->PrepareBoxes(numLines);
	// a set of plans per tile, every k down to 2: the processing between two calls of IterateTS() may leave fewer timesteps
	// 3D blocking (8 phases) is opt-in via OPENEMS_CPU_TBLOCK3D=1; default 2D (4 phases) + L1-pipelined V+I is faster
	const char* env3d = std::getenv("OPENEMS_CPU_TBLOCK3D");
	const bool enable3D = canSplitF && (env3d && std::string(env3d)=="1");
	auto add = [&](unsigned int kmax, unsigned int width) {
		std::vector<Engine_BlockedPlan> plans;
		const unsigned int widthF = std::max(64u, 2*kmax+1);
		const bool use3D = !explicitTile && enable3D && (numLines[m_FastAxis] >= 2*widthF);
		for (unsigned int kk=kmax; kk>=2; --kk)
		{
			if (use3D)
				plans.push_back(Engine_BlockedPlan::Tiles3D(numLines, numThreads, m_SplitAxis, m_MidAxis, m_FastAxis, width, width, widthF, kk));
			else
				plans.push_back(Engine_BlockedPlan::Tiles(numLines, numThreads, m_SplitAxis, m_MidAxis, width, width, kk));
		}
		choice.candidates.push_back(plans);
	};
	// the seconds per trial: OPENEMS_CPU_TRIAL, default 0.5 with the automatic tiles, none with given ones
	choice.trialSeconds = Engine_NumberFromEnv("OPENEMS_CPU_TRIAL", explicitTile ? 0 : 0.5, true);
	if (!explicitTile)
	{
		// the tile from the estimate, and as candidates the tiles of up to 2 timesteps more and fewer (up to
		// 10, at least 2): the estimate is off by a cache shared or split other than it says, a working set
		// larger than counted. The thread pool searches them from the estimate as long as they get faster
		// (Engine_BlockedChoice)
		tiles.clear();
		for (unsigned int kk=std::min(k+2, 10u); kk+2>=k && kk>=2; --kk)
		{
			if (kk==k)
				choice.start = tiles.size();
			tiles.push_back(std::make_pair(kk, 2*kk+1));
		}
	}
	for (size_t t=0; t<tiles.size(); ++t)
		add(tiles[t].first, tiles[t].second);
	if (g_settings.GetVerboseLevel()>0)
	{
		const Engine_BlockedPlan& plan = choice.candidates[choice.start][0];
		cout << "Engine_CPU: temporal blocking, up to " << k << " timesteps per block, tiles of " << W << " lines along "
		     << (char)('x'+m_SplitAxis) << " and " << (char)('x'+m_MidAxis) << ", " << plan.tiles[0] << "x" << plan.tiles[1] << " tiles" << endl;
		if ((choice.trialSeconds>0) && (tiles.size()>1))
		{
			cout << "Engine_CPU: tiles to try (timesteps:lines)";
			for (size_t t=0; t<tiles.size(); ++t)
				cout << " " << t+1 << ") " << tiles[t].first << ":" << tiles[t].second;
			cout << ", and the flat sweep, " << choice.trialSeconds << " s each" << endl;
		}
		else if (choice.trialSeconds>0)
			cout << "Engine_CPU: trying the tile and the flat sweep, " << choice.trialSeconds << " s each" << endl;
	}
	return true;
}

unsigned int Engine_CPU::DefaultThreads() const
{
	// all physical cores: the blocked plans keep them busy (no ramp as for the SSE engine); SMT siblings
	// share the core and its caches, measured slower (pml M: 8 cores 1200 MC/s, 16 threads 1050)
	return std::min(PhysicalCores(), AvailableThreads());
}

bool Engine_CPU::CalcFastEnergy(const unsigned int numNodes[3], double& E_energy, double& H_energy) const
{
	const unsigned int nS = numNodes[m_SplitAxis], nM = numNodes[m_MidAxis], nF = numNodes[m_FastAxis];
	const size_t sN = volt_ptr->stride(0), sS = volt_ptr->stride(1+m_SplitAxis), sM = volt_ptr->stride(1+m_MidAxis);
	const float* const V = volt_ptr->data();
	const float* const I = curr_ptr->data();
	// a sum per line of the split axis, added in line order: the same result for any number of threads
	std::vector<double> e(nS, 0), h(nS, 0);
	// threads of the engine's count, each 64 K nodes at least (~0.1 ms of work, more than a thread's start);
	// tiny models on this thread alone
	const size_t nodes = (size_t)nS*nM*nF;
	const unsigned int numThreads = (unsigned int)std::max<size_t>(1, std::min<size_t>(SetupThreads(), nodes>>16));
	ParallelFor(nS, numThreads, [&](unsigned int, size_t s0, size_t s1) {
		for (size_t s=s0; s<s1; ++s)
		{
			double es = 0, hs = 0;
			for (int n=0; n<3; ++n)
				for (unsigned int m=0; m<nM; ++m)
				{
					const float* v = V + n*sN + s*sS + m*sM;
					const float* c = I + n*sN + s*sS + m*sM;
					for (unsigned int f=0; f<nF; ++f)
					{
						es += v[f]*v[f];   // the products in float, as the interface did
						hs += c[f]*c[f];
					}
				}
			e[s] = es;
			h[s] = hs;
		}
	});
	E_energy = H_energy = 0;
	for (unsigned int s=0; s<nS; ++s)
	{
		E_energy += e[s];
		H_energy += h[s];
	}
	return true;
}

void Engine_CPU::UpdateVoltages(const Engine_Box& box)
{
	m_UpdateVoltages(m_Kernel, box.start, box.stop);
}

void Engine_CPU::UpdateCurrents(const Engine_Box& box)
{
	m_UpdateCurrents(m_Kernel, box.start, box.stop);
}

void Engine_CPU::UpdateVoltagesAndCurrents(const Engine_Box& boxV, const Engine_Box& boxI)
{
	const int S = m_SplitAxis;
	const unsigned int vs0 = boxV.start[S], vs1 = boxV.stop[S];
	const unsigned int is0 = boxI.start[S], is1 = boxI.stop[S];
	// Pipeline plane-by-plane along S: update V(s) then immediately I(s-1) while V(s-1) and V(s) sit hot in L1d cache!
	if (vs0 < vs1 && is0 < is1 && (is0 + 1 >= vs0) && (is1 <= vs1))
	{
		unsigned int sv0[3] = {boxV.start[0], boxV.start[1], boxV.start[2]};
		unsigned int sv1[3] = {boxV.stop[0],  boxV.stop[1],  boxV.stop[2]};
		unsigned int si0[3] = {boxI.start[0], boxI.start[1], boxI.start[2]};
		unsigned int si1[3] = {boxI.stop[0],  boxI.stop[1],  boxI.stop[2]};
		for (unsigned int s = vs0; s < vs1; ++s)
		{
			sv0[S] = s; sv1[S] = s + 1;
			m_UpdateVoltages(m_Kernel, sv0, sv1);
			if (s > 0 && (s - 1) >= is0 && (s - 1) < is1)
			{
				si0[S] = s - 1; si1[S] = s;
				m_UpdateCurrents(m_Kernel, si0, si1);
			}
		}
		if (vs1 > 0 && (vs1 - 1) < is1)
		{
			si0[S] = std::max(is0, vs1 - 1); si1[S] = is1;
			m_UpdateCurrents(m_Kernel, si0, si1);
		}
		return;
	}
	m_UpdateVoltages(m_Kernel, boxV.start, boxV.stop);
	m_UpdateCurrents(m_Kernel, boxI.start, boxI.stop);
}
