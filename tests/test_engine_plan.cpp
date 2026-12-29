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
  Tests for the plans of Engine_ThreadPool. The flat plan (Engine_Plan): in
  every half step each cell the engine updates is in exactly one box of
  exactly one thread, the voltages on [0, numLines), the currents on
  [0, numLines-1) per axis, and no thread gets more boxes than the plan has
  threads for. The blocked plans (Engine_BlockedPlan) by a stamp check: a
  time level per cell, each update checked to find the cell and its
  neighbours at the levels the Yee scheme needs, no cell touched by two
  threads in one phase, and every cell at k after the block. The worker test
  drives a CPU engine across blocks and compares every field value with an
  independent one-thread flat sweep.

  Build with -DOPENEMS_BUILD_TESTS=ON and run it through ctest:

    cmake -DOPENEMS_BUILD_TESTS=ON <the usual options> ..
    make && ctest --output-on-failure

  Exits non-zero and prints "FAIL: ..." per failed check.
*/

#include "FDTD/engine_plan.h"
#include "FDTD/engine_cpu.h"
#include "FDTD/engine_threadpool.h"
#include "FDTD/extensions/engine_extension.h"
#include "ContinuousStructure.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cout << "FAIL: " << msg << "\n"; ++fails; } } while (0)

// count per cell how often the boxes of all threads cover it, and check each
// cell inside [0, numLines - last) once and none outside
static void CheckCover(const std::vector< std::vector<Engine_Box> >& boxes, const unsigned int numLines[3],
                       unsigned int last, const std::string& what)
{
	const unsigned int n0 = numLines[0], n1 = numLines[1], n2 = numLines[2];
	std::vector<int> count((size_t)n0*n1*n2, 0);
	bool inside = true;
	for (const std::vector<Engine_Box>& thread : boxes)
		for (const Engine_Box& b : thread)
		{
			for (int n=0; n<3; ++n)
				inside = inside && b.stop[n]<=numLines[n];
			if (!inside)
				break;
			for (unsigned int i=b.start[0]; i<b.stop[0]; ++i)
				for (unsigned int j=b.start[1]; j<b.stop[1]; ++j)
					for (unsigned int k=b.start[2]; k<b.stop[2]; ++k)
						++count[((size_t)i*n1 + j)*n2 + k];
		}
	CHECK(inside, what << ": a box reaches outside the domain");
	int bad = 0;
	for (unsigned int i=0; i<n0; ++i)
		for (unsigned int j=0; j<n1; ++j)
			for (unsigned int k=0; k<n2; ++k)
			{
				const bool updated = (i+last<n0) && (j+last<n1) && (k+last<n2);
				bad += count[((size_t)i*n1 + j)*n2 + k] != (updated ? 1 : 0);
			}
	CHECK(bad==0, what << ": " << bad << " cells not covered exactly once");
}

// the time levels of a block: a voltage at p (level t -> t+1) reads the currents at p and
// p-e_a (level t), a current at p (t -> t+1) the voltages at p and p+e_a (level t+1); along
// all three axes, which covers the curl of every component
static void CheckBlocked(const Engine_BlockedPlan& plan, const unsigned int numLines[3], const std::string& what)
{
	const unsigned int n0 = numLines[0], n1 = numLines[1], n2 = numLines[2];
	const size_t cells = (size_t)n0*n1*n2;
	std::vector<int> vlev(cells, 0), ilev(cells, 0);
	auto idx = [&](const unsigned int p[3]) {return ((size_t)p[0]*n1 + p[1])*n2 + p[2];};
	int bad = 0, race = 0;
	for (const auto& phase : plan.phases)
	{
		// who writes and who reads each cell in this phase, per field
		std::vector<int> writer[2] = {std::vector<int>(cells, -1), std::vector<int>(cells, -1)};
		std::vector<int> reader[2] = {std::vector<int>(cells, -1), std::vector<int>(cells, -1)};
		auto touch = [&](std::vector<int>& who, size_t i, int th) {
			if ((who[i]>=0) && (who[i]!=th)) return false;
			who[i] = th; return true;};
		for (size_t th=0; th<phase.size(); ++th)
			for (const Engine_Step& st : phase[th])
			{
				const unsigned int last = st.volt ? 0 : 1;
				for (int a=0; a<3; ++a)
					if (st.box.stop[a]+last>numLines[a])
						++bad;
				unsigned int p[3];
				for (p[0]=st.box.start[0]; p[0]<st.box.stop[0]; ++p[0])
					for (p[1]=st.box.start[1]; p[1]<st.box.stop[1]; ++p[1])
						for (p[2]=st.box.start[2]; p[2]<st.box.stop[2]; ++p[2])
						{
							const size_t i = idx(p);
							const int t = st.t;
							std::vector<int>& own = st.volt ? vlev : ilev;
							std::vector<int>& other = st.volt ? ilev : vlev;
							const int f = st.volt ? 0 : 1;
							if (own[i]!=t)
								++bad;
							if (!touch(writer[f], i, th) || ((reader[f][i]>=0) && (reader[f][i]!=(int)th)))
								++race;
							const int need = st.volt ? t : t+1;
							// the cell itself and its neighbours of the other field
							for (int a=-1; a<3; ++a)
							{
								unsigned int q[3] = {p[0], p[1], p[2]};
								if (a>=0)
								{
									if (st.volt) { if (q[a]==0) continue; --q[a]; }
									else         { ++q[a]; }
								}
								const bool exists = st.volt ? (q[0]+1<n0 && q[1]+1<n1 && q[2]+1<n2) : true;
								if (!exists)
									continue;   // a voltage on the last line of an axis has no current there
								const size_t j = idx(q);
								if (other[j]!=need)
									++bad;
								if ((writer[1-f][j]>=0) && (writer[1-f][j]!=(int)th))
									++race;
								reader[1-f][j] = (reader[1-f][j]<0 || reader[1-f][j]==(int)th) ? th : -2;
							}
							own[i] = t+1;
						}
			}
	}
	int unfinished = 0;
	for (unsigned int i=0; i<n0; ++i)
		for (unsigned int j=0; j<n1; ++j)
			for (unsigned int k=0; k<n2; ++k)
			{
				const unsigned int p[3] = {i, j, k};
				unfinished += vlev[idx(p)] != (int)plan.k;
				if ((i+1<n0) && (j+1<n1) && (k+1<n2))
					unfinished += ilev[idx(p)] != (int)plan.k;
			}
	CHECK(bad==0, what << ": " << bad << " updates out of order or out of the domain");
	CHECK(race==0, what << ": " << race << " cells touched by two threads in one phase");
	CHECK(unfinished==0, what << ": " << unfinished << " cells not at level k after the block");
}

namespace
{
// Drive one cell, on a tile boundary for k=3, with a time-dependent voltage. A hook
// requiring a coherent grid splits the first call into 6 blocked, 1 flat, 6 blocked.
class PlanSource : public Engine_Extension
{
public:
	explicit PlanSource(Engine* engine) : Engine_Extension(nullptr) {SetEngine(engine);}
	bool SupportsBoxes() const override {return true;}
	bool NeedsFlatStep(unsigned int ts) const override {return ts==6;}
	void Apply2Voltages() override {Drive(m_Eng->GetNumberOfTimesteps());}
	void Apply2VoltagesBox(const Engine_Box& box, unsigned int ts) override
	{
		if (box.Contains(7, 7, 7))
			Drive(ts);
	}

private:
	void Drive(unsigned int ts) {m_Eng->SetVolt(2, 7, 7, 7, (int)(ts%13)-6);}
};

// Keep both engines on the same kernels and mesh. Force the plan directly so
// that neither cache size nor the tuning trials can select the flat sweep.
class PlanEngine : public Engine_CPU
{
public:
	PlanEngine(const Operator* op, unsigned int depth) : Engine_CPU(op), kmax(depth)
	{
		SetNumThreads(1);
		Init();
		m_Eng_exts.push_back(new PlanSource(this));
	}

protected:
	bool BuildBlockedPlans(unsigned int threads, Engine_BlockedChoice& choice) override
	{
		if (!kmax)
			return false;
		choice.candidates.resize(1);
		const unsigned int w = 2*kmax+1;
		for (unsigned int k=kmax; k>=2; --k)
			choice.candidates.front().push_back(Engine_BlockedPlan::Tiles(numLines, threads, m_SplitAxis, m_MidAxis, w, w, k));
		return true;
	}

private:
	const unsigned int kmax;
};

class PlanPool : public Engine_ThreadPool
{
public:
	explicit PlanPool(Engine* engine) : Engine_ThreadPool(engine, 4) {}
	bool RanGraph() const {return !m_Graph.Empty() && m_QueueTail.load()>m_Graph.before.size();}
	unsigned long long FlatSteps() const {return m_TS_flat;}
};

static void CheckWorkers()
{
	ContinuousStructure csx;
	CSRectGrid* grid = csx.GetGrid();
	grid->SetDeltaUnit(1e-3);
	for (int a=0; a<3; ++a)
		for (int i=0; i<17+a; ++i)
			grid->AddDiscLine(a, i);
	csx.Update();
	Excitation exc;
	exc.SetupDiracPulse(1e9);
	std::unique_ptr<Operator> op(Operator::New(1));
	op->SetExcitationSignal(&exc);
	op->SetEngineType(Engine_Types::CPU);
	op->SetGeometryCSX(&csx);
	if (op->CalcECOperator()!=0)
	{
		CHECK(false, "worker test operator setup");
		return;
	}
	for (unsigned int k : {2u, 3u})
	{
		PlanEngine flat(op.get(), 0), blocked(op.get(), k);
		PlanPool pool(&blocked);
		unsigned int ts = 0;
		// Reuse the queue. End just short of 64 blocks, then exactly on
		// the boundary, then cross it with a flat tail and a short block.
		for (unsigned int n : {13u, 64*k-1, 64*k, 64*k+1, 64*k+2})
		{
			flat.IterateTS(n);
			pool.IterateTS(n);
			ts += n;
			CHECK(flat.GetVolt(2, 7, 7, 7)==(int)((ts-1)%13)-6, "source at step " << ts);
			CHECK(blocked.GetNumberOfTimesteps()==ts, "wrong timestep at k=" << k << ", steps=" << ts);
			// The same CPU kernels visit whole lines in both runs. Only the schedule differs.
			for (bool volt : {true, false})
			{
				const auto* a = volt ? flat.GetVoltageArray() : flat.GetCurrentArray();
				const auto* b = volt ? blocked.GetVoltageArray() : blocked.GetCurrentArray();
				CHECK(std::equal(a->data(), a->data()+a->bytes()/sizeof(FDTD_FLOAT), b->data()),
				      (volt ? "voltages" : "currents") << " differ from flat sweep at k=" << k << ", steps=" << ts);
			}
		}
		CHECK(pool.RanGraph(), "workers never wrapped the piece queue at k=" << k);
		CHECK(pool.FlatSteps()==(k==2 ? 3u : 2u), "unexpected flat tails at k=" << k);
	}
}
}

int main()
{
	CheckWorkers();

	// odd sizes, a split axis with fewer lines than threads, and the minimum of 2 lines
	const unsigned int sizes[][3] = {{7, 5, 3}, {2, 9, 4}, {13, 2, 6}, {5, 6, 2}};
	for (const auto& numLines : sizes)
		for (int axis=0; axis<3; ++axis)
			for (unsigned int threads=1; threads<=9; ++threads)
			{
				std::ostringstream what;
				what << numLines[0] << "x" << numLines[1] << "x" << numLines[2]
				     << ", split " << "xyz"[axis] << ", " << threads << " threads";
				Engine_Plan plan = Engine_Plan::Flat(numLines, threads, axis);
				const unsigned int expect = std::min(threads, numLines[axis]);
				CHECK(plan.GetNumThreads()==expect && plan.curr.size()==expect,
				      what.str() << ": " << plan.GetNumThreads() << " threads in the plan, not " << expect);
				CheckCover(plan.volt, numLines, 0, what.str() + ", voltages");
				CheckCover(plan.curr, numLines, 1, what.str() + ", currents");
			}

	// parallelograms (one thread): widths that divide the axes and ones that do not, a short tail, a single tile,
	// a width of the whole mid axis (cut along the split axis only)
	const unsigned int bsizes[][3] = {{23, 4, 5}, {16, 5, 3}, {9, 3, 4}, {41, 3, 3}, {23, 17, 4}, {9, 30, 5}};
	const unsigned int pkw[][3] = {{1, 3, 3}, {2, 5, 5}, {3, 7, 9}, {2, 8, 6}, {4, 9, 9}, {2, 5, 1000}, {3, 7, 1000}};
	for (const auto& numLines : bsizes)
		for (int S=0; S<3; ++S)
			for (int M=0; M<3; ++M)
			{
				if (M==S)
					continue;
				for (const auto& p : pkw)
				{
					std::ostringstream what;
					what << numLines[0] << "x" << numLines[1] << "x" << numLines[2] << ", parallelograms along " << "xyz"[S] << " and "
					     << "xyz"[M] << ", k " << p[0] << ", widths " << p[1] << "x" << p[2];
					const Engine_BlockedPlan plan = Engine_BlockedPlan::Parallelograms(numLines, S, M, p[1], p[2], p[0]);
					CHECK(plan.k==p[0], what.str() << ": k " << plan.k);
					const unsigned int tS = std::max(1u, numLines[S]/std::max(p[1], 2*p[0]+1));
					const unsigned int tM = std::max(1u, numLines[M]/std::max(p[2], 2*p[0]+1));
					CHECK(plan.tiles[0]==tS && plan.tiles[1]==tM, what.str() << ": " << plan.tiles[0] << "x" << plan.tiles[1] << " tiles, not " << tS << "x" << tM);
					CHECK(plan.GetNumThreads()==1 && plan.phases.size()==1, what.str() << ": not one thread in one phase");
					CheckBlocked(plan, numLines, what.str());
				}
			}

	// tiles along two axes: widths that divide the axes and ones that do not, a single tile along one or both
	const unsigned int tsizes[][3] = {{23, 17, 4}, {16, 9, 3}, {9, 30, 5}, {5, 5, 6}};
	const unsigned int kww[][3] = {{2, 5, 5}, {3, 7, 9}, {2, 8, 6}, {4, 9, 9}, {2, 5, 30}};
	for (const auto& numLines : tsizes)
		for (int S=0; S<3; ++S)
			for (int M=0; M<3; ++M)
			{
				if (M==S)
					continue;
				for (const auto& p : kww)
					for (unsigned int threads : {1u, 2u, 3u, 8u})
					{
						std::ostringstream what;
						what << numLines[0] << "x" << numLines[1] << "x" << numLines[2] << ", tiles along " << "xyz"[S] << " and "
						     << "xyz"[M] << ", k " << p[0] << ", widths " << p[1] << "x" << p[2] << ", " << threads << " threads";
						const Engine_BlockedPlan plan = Engine_BlockedPlan::Tiles(numLines, threads, S, M, p[1], p[2], p[0]);
						CHECK(plan.k==p[0], what.str() << ": k " << plan.k);
						const unsigned int tS = std::max(1u, numLines[S]/std::max(p[1], 2*p[0]+1));
						const unsigned int tM = std::max(1u, numLines[M]/std::max(p[2], 2*p[0]+1));
						CHECK(plan.tiles[0]==tS && plan.tiles[1]==tM, what.str() << ": " << plan.tiles[0] << "x" << plan.tiles[1] << " tiles, not " << tS << "x" << tM);
						CHECK(plan.GetNumThreads()==threads, what.str() << ": " << plan.GetNumThreads() << " threads in the plan");
						CHECK(plan.phases.size()<=4, what.str() << ": " << plan.phases.size() << " phases");
						CheckBlocked(plan, numLines, what.str());
					}
			}

	// 3D tiles along all three axes (S, M, F): up to 8 phases, causal order & zero races
	const unsigned int t3sizes[][3] = {{23, 17, 25}, {16, 15, 19}, {11, 21, 13}};
	const unsigned int k3ww[][4] = {{2, 5, 5, 7}, {3, 7, 9, 7}, {2, 7, 7, 11}, {4, 9, 9, 9}};
	for (const auto& numLines : t3sizes)
		for (int F=0; F<3; ++F)
		{
			const int S = (F+1)%3, M = (F+2)%3;
			for (const auto& p : k3ww)
				for (unsigned int threads : {1u, 3u, 8u})
				{
					std::ostringstream what;
					what << numLines[0] << "x" << numLines[1] << "x" << numLines[2] << ", tiles3d S=" << "xyz"[S]
					     << " M=" << "xyz"[M] << " F=" << "xyz"[F] << ", k " << p[0] << ", widths " << p[1] << "x" << p[2] << "x" << p[3]
					     << ", " << threads << " threads";
					const Engine_BlockedPlan plan = Engine_BlockedPlan::Tiles3D(numLines, threads, S, M, F, p[1], p[2], p[3], p[0]);
					CHECK(plan.k==p[0], what.str() << ": k " << plan.k);
					CHECK(plan.phases.size()<=8, what.str() << ": " << plan.phases.size() << " phases");
					CHECK(plan.pieces.size()==plan.phases.size(), what.str() << ": pieces/phases size mismatch");
					CheckBlocked(plan, numLines, what.str());
				}
		}

	if (fails==0)
		std::cout << "all Engine_Plan checks passed\n";
	return fails ? 1 : 0;
}
