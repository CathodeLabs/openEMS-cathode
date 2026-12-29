/*
*	Copyright (C) 2010 Sebastian Held (sebastian.held@gmx.de)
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

#include <algorithm>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "engine_threadpool.h"
#include "engine.h"
#include "extensions/engine_extension.h"
#include "tools/denormal.h"
#include "tools/useful.h"

using std::cout;
using std::endl;

//! One worker thread of Engine_ThreadPool
class Engine_ThreadPool_Worker
{
public:
	Engine_ThreadPool_Worker(Engine_ThreadPool* pool, unsigned int threadID) : m_pool(pool), m_threadID(threadID) {}
	void operator()();

protected:
	//! a block of \a k timesteps from \a ts on, phase by phase with a barrier after each
	void Phases(unsigned int k, unsigned int ts, unsigned int& phaseSeq);
	Engine_ThreadPool* m_pool;
	unsigned int m_threadID;
};

void Engine_ThreadPool_Worker::Phases(unsigned int k, unsigned int ts, unsigned int& phaseSeq)
{
	const std::vector<Engine_BlockedPlan>& plans = m_pool->BlockedPlans();
	const Engine_BlockedPlan& plan = plans[plans.front().k - k];
	const bool useSteal = !plan.pieces.empty() && (plan.pieces.size()==plan.phases.size());
	for (size_t p=0; p<plan.phases.size(); ++p)
	{
		if (useSteal)
		{
			const auto& phasePieces = plan.pieces[p];
			std::atomic<size_t>& cursor = m_pool->m_PhaseCursor[phaseSeq & 15u];
			for (;;)
			{
				const size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
				if (idx >= phasePieces.size())
					break;
				m_pool->BlockedPiece(phasePieces[idx], ts);
			}
			if (m_threadID == 0)
				m_pool->m_PhaseCursor[(phaseSeq + 8u) & 15u].store(0, std::memory_order_relaxed);
			++phaseSeq;
		}
		else
		{
			const auto& phase = plan.phases[p];
			if (m_threadID<phase.size())
				for (const Engine_Step& step : phase[m_threadID])
					m_pool->BlockedStep(step, ts + step.t);
		}
		m_pool->m_IterateBarrier->wait();
	}
}

void Engine_ThreadPool_Worker::operator()()
{
	// speed up the calculation of denormal floating point values (flush-to-zero)
	Denormal::Disable();

	const size_t numGrids = m_pool->m_Grids.size();
	while (!m_pool->m_stopThreads)
	{
		// wait for start
		m_pool->m_startBarrier->wait();

		if (m_pool->m_stopThreads)
			return;

		unsigned int flat = m_pool->m_iterTS;
		if (m_pool->m_Blocked)
		{
			// blocks as long as the timesteps left and the extensions allow (Engine_Extension::NeedsFlatStep()),
			// the rest as single flat steps; every thread finds the same lengths
			unsigned int ts = m_pool->m_Eng->numTS;
			unsigned int left = m_pool->m_iterTS;
			unsigned int phaseSeq = 0;
			while (left>0)
			{
				const std::vector<unsigned int> blocks = m_pool->BlockLengths(ts, left);
				unsigned int done = 0;
				for (unsigned int k : blocks)
					done += k;
				if (!blocks.empty())
				{
					if (!m_pool->m_Graph.Empty())
					{
						if (m_threadID == 0)
							m_pool->StartGraph(blocks.size());
						m_pool->m_IterateBarrier->wait();
						m_pool->RunGraph(blocks, ts);
					}
					else
					{
						unsigned int t = ts;
						for (unsigned int k : blocks)
						{
							Phases(k, t, phaseSeq);
							t += k;
						}
					}
					if (m_threadID == 0)
						m_pool->m_TS_blocked += done;
				}
				else
				{
					// a flat step at the count the hooks read
					if (m_threadID == 0)
					{
						if (m_pool->m_Eng->numTS!=ts)   // unchanged at the start, where the others may still read it
							m_pool->m_Eng->numTS = ts;
						++m_pool->m_TS_flat;
					}
					m_pool->m_IterateBarrier->wait();
					m_pool->VoltageHalfStep(0, m_threadID);
					m_pool->CurrentHalfStep(0, m_threadID);
				}
				ts += std::max(done, 1u);
				left -= std::max(done, 1u);
				m_pool->m_IterateBarrier->wait();
			}
			if (m_threadID == 0)
				m_pool->m_Eng->numTS = ts;
			flat = 0;
		}
		else if (m_threadID == 0)
			m_pool->m_TS_flat += flat;   // the flat sweep, e.g. after the trials chose it

		for (unsigned int iter=0; iter<flat; ++iter)
		{
			for (size_t g=0; g<numGrids; ++g)
				m_pool->VoltageHalfStep(g, m_threadID);
			m_pool->SyncSubGrids(m_threadID, true);

			for (size_t g=0; g<numGrids; ++g)
				m_pool->CurrentHalfStep(g, m_threadID);
			m_pool->SyncSubGrids(m_threadID, false);

			if (m_threadID == 0)
				for (size_t g=0; g<numGrids; ++g)
					++m_pool->m_Grids[g]->numTS; // only the first thread increments numTS
		}

		m_pool->m_stopBarrier->wait();
	}
}

void Engine_ThreadPool::VoltageHalfStep(size_t g, unsigned int threadID)
{
	Engine* eng = m_Grids[g];
	// pre voltage stuff...
	DoPreVoltageUpdates(eng, threadID);

	//voltage updates
	if (threadID<m_Plans[g].GetNumThreads())
		for (const Engine_Box& box : m_Plans[g].volt[threadID])
			eng->UpdateVoltages(box);

	m_IterateBarrier->wait();

	//post voltage stuff...
	DoPostVoltageUpdates(eng, threadID);
	Apply2Voltages(eng, threadID);
}

void Engine_ThreadPool::CurrentHalfStep(size_t g, unsigned int threadID)
{
	Engine* eng = m_Grids[g];
	//pre current stuff
	DoPreCurrentUpdates(eng, threadID);

	//current updates
	if (threadID<m_Plans[g].GetNumThreads())
		for (const Engine_Box& box : m_Plans[g].curr[threadID])
			eng->UpdateCurrents(box);

	m_IterateBarrier->wait();

	//post current stuff
	DoPostCurrentUpdates(eng, threadID);
	Apply2Current(eng, threadID);
}

void Engine_ThreadPool::Trial(unsigned int iterTS, double seconds)
{
	m_TrialTS += iterTS;
	m_TrialSeconds += seconds;
	const double target = (m_Trial < 0) ? std::min(0.015, 0.25 * m_Choice.trialSeconds) : m_Choice.trialSeconds;
	if (m_TrialSeconds < target)
	{
		// a trial far behind ends early: on a large model the flat sweep runs at a fraction of the speed
		double fastest = 0;
		for (double speed : m_TrialSpeed)
			fastest = std::max(fastest, speed);
		// and one less far behind later
		const double slow = (m_TrialSeconds < 0.3*m_Choice.trialSeconds) ? 0.78 : 0.92;
		if ((m_Trial<0) || (m_TrialSeconds < 0.1*m_Choice.trialSeconds) || (m_TrialTS/m_TrialSeconds > slow*fastest))
			return;
	}
	const int n = m_Choice.candidates.size();   // the trials 0..n-1 the candidates, n the flat sweep
	const int start = m_Choice.start;
	if (m_Trial>=0)
		m_TrialSpeed[m_Trial] = m_TrialTS/m_TrialSeconds;
	m_TrialTS = 0;
	m_TrialSeconds = 0;
	// the next trial: a line search along the candidates from the start (Engine_BlockedChoice), then the flat sweep
	int next = n;
	if (m_Trial<0)
		next = start;
	else if (m_Trial<n)
	{
		const int c = m_Trial;
		int from = c;
		if (c==start)
			m_TrialDir = (start+1<n) ? 1 : -1;
		else if (m_TrialSpeed[c] <= m_TrialSpeed[c-m_TrialDir])
		{
			// slower than the one before: done, unless it was the first step, then from the start the other way
			if ((m_TrialDir>0) && (c==start+1))
			{
				m_TrialDir = -1;
				from = start;
			}
			else
				m_TrialDir = 0;
		}
		if ((m_TrialDir!=0) && (from+m_TrialDir>=0) && (from+m_TrialDir<n))
			next = from+m_TrialDir;
	}
	if (m_Trial<n)
	{
		m_Trial = next;
		SetActive((next<n) ? next : -1);
		return;
	}
	// done: the fastest of those tried
	int best = n;
	for (int t=0; t<n; ++t)
		if (m_TrialSpeed[t] > m_TrialSpeed[best])
			best = t;
	SetActive((best<n) ? best : -1);
	m_Trying = false;
	m_Eng->MarkTrialsEnd();
	if (g_settings.GetVerboseLevel()>0)
	{
		// in MC/s like the progress of the run
		const double cells = m_Eng->Op->GetNumberCells();
		// on its own stream, setprecision would stay set on cout
		std::ostringstream line;
		line << "Multithreaded engine: tried" << std::fixed << std::setprecision(1);
		for (int t=0; t<=n; ++t)
			if (m_TrialSpeed[t]>0)
				line << ((t<n) ? " tile " + std::to_string(t+1) : std::string(", flat")) << " "
				     << m_TrialSpeed[t]*cells*1e-6 << " MC/s";
		line << "; running " << ((best<n) ? "tile " + std::to_string(best+1) : std::string("flat"));
		cout << line.str() << endl;
	}
}

void Engine_ThreadPool::CheckPlanBox(const Engine* eng, const Engine_Box& box, bool currents)
{
	if (!eng->CanUpdateBox(box, currents))
		throw std::logic_error("Engine_ThreadPool: a box of the plan the engine cannot update");
}

void Engine_ThreadPool::SetActive(int active)
{
	m_Active = active;
	m_Blocked = (active>=0);
	if (!m_Blocked)
	{
		m_Graph = PieceGraph();
		return;
	}
	if ((size_t)active < m_GraphBuilt.size() && m_GraphBuilt[active])
	{
		m_Graph = m_GraphCache[active];
		const size_t count = m_Graph.before.size();
		if (count > 0)
		{
			m_Pieces.reset(new PieceState[count]);
			m_Queue.reset(new QueueSlot[count]);
			m_QueueHead.store(0, std::memory_order_relaxed);
			m_QueueTail.store(0, std::memory_order_relaxed);
		}
		return;
	}
	BuildGraph();
	if ((size_t)active < m_GraphBuilt.size())
	{
		m_GraphCache[active] = m_Graph;
		m_GraphBuilt[active] = 1;
	}
}

std::vector<unsigned int> Engine_ThreadPool::BlockLengths(unsigned int ts, unsigned int left) const
{
	const unsigned int kmax = BlockedPlans().front().k;
	// up to 64 blocks at once: the scan for a flat step stays short
	const unsigned int most = (unsigned int)std::min<unsigned long long>(left, 64ull*kmax);
	unsigned int n = 0;
	while (n<most)
	{
		bool flat = false;
		for (const Engine_Extension* ext : m_Eng->m_Eng_exts)
			flat = flat || ext->NeedsFlatStep(ts+n);
		if (flat)
			break;
		++n;
	}
	std::vector<unsigned int> blocks;
	if (n<2)
		return blocks;
	if ((kmax==2) && (n&1))
		--n;   // the plans have no single step
	// as few blocks as possible, no short one at the end: that would be a slow one, or a flat step
	const unsigned int count = (n+kmax-1)/kmax;
	for (unsigned int i=0; i<count; ++i)
		blocks.push_back(n/count + ((i<n%count) ? 1 : 0));
	return blocks;
}

namespace
{
//! The lines [lo, hi) per axis, empty at first
struct Extent
{
	unsigned int lo[3] = {UINT_MAX, UINT_MAX, UINT_MAX}, hi[3] = {0, 0, 0};
	void Add(const Engine_Box& box, unsigned int below, unsigned int above)
	{
		for (int a=0; a<3; ++a)
		{
			lo[a] = std::min(lo[a], box.start[a] - std::min(below, box.start[a]));
			hi[a] = std::max(hi[a], box.stop[a] + above);
		}
	}
	bool Meets(const Extent& e) const
	{
		for (int a=0; a<3; ++a)
			if ((lo[a]>=e.hi[a]) || (e.lo[a]>=hi[a]))
				return false;
		return true;
	}
};
//! What a piece writes and reads in a block, [voltages, currents]
struct Footprint
{
	Extent write[2], read[2], all;
	bool Shares(const Footprint& f) const
	{
		for (int i=0; i<2; ++i)
			if (write[i].Meets(f.write[i]) || write[i].Meets(f.read[i]) || read[i].Meets(f.write[i]))
				return true;
		return false;
	}
};
}

void Engine_ThreadPool::BuildGraph()
{
	m_Graph = PieceGraph();
	if (!m_Blocked)
		return;
	const std::vector<Engine_BlockedPlan>& plans = BlockedPlans();
	const Engine_BlockedPlan& first = plans.front();
	PieceGraph graph;
	std::vector<size_t> phase;
	for (size_t p=0; p<first.pieces.size(); ++p)
		phase.insert(phase.end(), first.pieces[p].size(), p);
	const size_t count = phase.size();
	if ((count==0) || (count>=UINT32_MAX))
		return;
	std::vector<Footprint> foot(count);
	const std::vector<Engine_Extension*>& exts = m_Eng->m_Eng_exts;
	auto isTouched = [&](const Engine_Box& b) {
		for (size_t n = 0; n < exts.size(); ++n)
			if (exts[n]->TouchesBox(b))
				return true;
		return false;
	};
	for (const Engine_BlockedPlan& plan : plans)
	{
		// the same pieces in every plan
		if (plan.pieces.size()!=first.pieces.size())
			return;
		std::vector<const std::vector<Engine_Step>*> steps;
		std::vector<std::vector<CompiledStep>> compiled;
		for (size_t p=0; p<plan.pieces.size(); ++p)
		{
			if (plan.pieces[p].size()!=first.pieces[p].size())
				return;
			for (const std::vector<Engine_Step>& piece : plan.pieces[p])
			{
				Footprint& f = foot[steps.size()];
				for (const Engine_Step& step : piece)
				{
					// a voltage reads the currents one line below, a current the voltages one line above; the
					// current hooks of the extensions see the last line too (BlockedStep())
					const int own = step.volt ? 0 : 1;
					Engine_Box box = step.box;
					for (int a=0; a<3; ++a)
						if (!step.volt && (box.stop[a]+1==m_Eng->numLines[a]))
							++box.stop[a];
					f.write[own].Add(box, 0, 0);
					f.read[1-own].Add(box, step.volt ? 1 : 0, step.volt ? 0 : 1);
					f.all.Add(box, 1, 1);
				}
				std::vector<CompiledStep> csteps;
				const size_t nSteps = piece.size();
				csteps.reserve(nSteps);
				for (size_t i = 0; i < nSteps; )
				{
					if (i + 1 < nSteps && piece[i].volt && !piece[i + 1].volt && piece[i].t == piece[i + 1].t)
					{
						Engine_Box hookI = piece[i + 1].box;
						for (int a = 0; a < 3; ++a)
							if (hookI.stop[a] + 1 == m_Eng->numLines[a])
								hookI.stop[a] = m_Eng->numLines[a];
						if (!isTouched(piece[i].box) && !isTouched(hookI))
						{
							csteps.push_back(CompiledStep{(uint16_t)i, CompiledStep::FUSED_VI});
							i += 2;
							continue;
						}
					}
					Engine_Box hook = piece[i].box;
					if (!piece[i].volt)
						for (int a = 0; a < 3; ++a)
							if (hook.stop[a] + 1 == m_Eng->numLines[a])
								hook.stop[a] = m_Eng->numLines[a];
					const uint8_t mode = isTouched(hook) ? CompiledStep::EXT :
					                     (piece[i].volt ? CompiledStep::VOLT_ONLY : CompiledStep::CURR_ONLY);
					csteps.push_back(CompiledStep{(uint16_t)i, mode});
					++i;
				}
				steps.push_back(&piece);
				compiled.push_back(std::move(csteps));
			}
		}
		graph.steps.push_back(std::move(steps));
		graph.compiled.push_back(std::move(compiled));
	}
	// the pieces that share cells: a sweep along the axis with the most different positions
	int axis = 0;
	size_t most = 0;
	for (int a=0; a<3; ++a)
	{
		std::vector<unsigned int> lo;
		for (const Footprint& f : foot)
			lo.push_back(f.all.lo[a]);
		std::sort(lo.begin(), lo.end());
		const size_t n = std::unique(lo.begin(), lo.end()) - lo.begin();
		if (n>most)
		{
			most = n;
			axis = a;
		}
	}
	std::vector<uint32_t> order(count);
	for (size_t i=0; i<count; ++i)
		order[i] = (uint32_t)i;
	std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {return foot[a].all.lo[axis] < foot[b].all.lo[axis];});
	graph.before.resize(count);
	graph.after.resize(count);
	for (size_t i=0; i<count; ++i)
		for (size_t j=i+1; (j<count) && (foot[order[j]].all.lo[axis] < foot[order[i]].all.hi[axis]); ++j)
		{
			uint32_t a = order[i], b = order[j];
			if (!foot[a].Shares(foot[b]))
				continue;
			if (phase[a]==phase[b])
				return;
			if (phase[a]>phase[b])
				std::swap(a, b);
			graph.after[a].push_back(b);
			graph.before[b].push_back(a);
		}
	m_Pieces.reset(new PieceState[count]);
	m_Queue.reset(new QueueSlot[count]);
	m_QueueHead.store(0, std::memory_order_relaxed);
	m_QueueTail.store(0, std::memory_order_relaxed);
	m_Graph = std::move(graph);
}

void Engine_ThreadPool::PushPiece(uint32_t piece)
{
	const uint64_t n = m_QueueTail.fetch_add(1, std::memory_order_relaxed);
	QueueSlot& slot = m_Queue[n % m_Graph.before.size()];   // free: a piece is in the queue at most once
	slot.piece.store(piece, std::memory_order_relaxed);
	slot.seq.store(n+1, std::memory_order_release);
}

bool Engine_ThreadPool::PopPiece(uint32_t& piece)
{
	uint64_t n = m_QueueHead.load(std::memory_order_relaxed);
	for (;;)
	{
		QueueSlot& slot = m_Queue[n % m_Graph.before.size()];
		if (slot.seq.load(std::memory_order_acquire) != n+1)
		{
			const uint64_t now = m_QueueHead.load(std::memory_order_relaxed);
			if (now==n)
				return false;
			n = now;
			continue;
		}
		piece = slot.piece.load(std::memory_order_relaxed);
		if (m_QueueHead.compare_exchange_weak(n, n+1, std::memory_order_acq_rel, std::memory_order_relaxed))
			return true;
	}
}

void Engine_ThreadPool::StartGraph(size_t numBlocks)
{
	const size_t count = m_Graph.before.size();
	for (size_t p=0; p<count; ++p)
	{
		m_Pieces[p].block = 0;
		m_Pieces[p].waiting.store((uint32_t)m_Graph.before[p].size(), std::memory_order_relaxed);
	}
	m_PiecesLeft.store(count*numBlocks, std::memory_order_relaxed);
	for (size_t p=0; p<count; ++p)
		if (m_Graph.before[p].empty())
			PushPiece((uint32_t)p);
}

void Engine_ThreadPool::RunGraph(const std::vector<unsigned int>& blocks, unsigned int ts)
{
	std::vector<unsigned int> start(1, ts);
	for (unsigned int k : blocks)
		start.push_back(start.back()+k);
	const unsigned int kmax = BlockedPlans().front().k;
	const uint32_t NONE = UINT32_MAX;
	uint32_t next = NONE;
	for (;;)
	{
		uint32_t p = next;
		if ((p==NONE) && !PopPiece(p))
		{
			// nothing ready: spin, then yield, until a piece is or all are done
			const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
			bool yield = false;
			for (unsigned int i=1; ; ++i)
			{
				if (m_QueueHead.load(std::memory_order_relaxed) != m_QueueTail.load(std::memory_order_relaxed) && PopPiece(p))
					break;
				if (m_PiecesLeft.load(std::memory_order_acquire)==0)
					return;
				if (!yield && ((i&127)==0))
					yield = std::chrono::steady_clock::now()-t0 > std::chrono::microseconds(30);
				if (yield)
					std::this_thread::yield();
				else
					Engine_SpinBarrier::Pause();
			}
		}
		next = NONE;
		PieceState& state = m_Pieces[p];
		const uint32_t block = state.block++;
		const std::vector<uint32_t>& before = m_Graph.before[p];
		const std::vector<uint32_t>& after = m_Graph.after[p];
		// for its next block; nothing counts it down before this one is done
		state.waiting.store((uint32_t)(before.size()+after.size()+1), std::memory_order_relaxed);

		const size_t planIdx = kmax - blocks[block];
		BlockedPieceCompiled(*m_Graph.steps[planIdx][p], m_Graph.compiled[planIdx][p], start[block]);

		// what it was the last to hold up: the first of them, of this block if any, runs here, its cells are in the cache
		auto finish = [&](uint32_t q) {
			if (m_Pieces[q].waiting.fetch_sub(1, std::memory_order_acq_rel)!=1)
				return;
			if (next==NONE)
				next = q;
			else
				PushPiece(q);
		};
		for (uint32_t q : after)
			finish(q);
		if (block+1<blocks.size())
		{
			for (uint32_t q : before)
				finish(q);
			finish(p);
		}
		m_PiecesLeft.fetch_sub(1, std::memory_order_acq_rel);
	}
}

void Engine_ThreadPool::BlockedPieceCompiled(const std::vector<Engine_Step>& steps, const std::vector<CompiledStep>& compiled, unsigned int ts)
{
	for (const CompiledStep& cs : compiled)
	{
		switch (cs.mode)
		{
		case CompiledStep::FUSED_VI:
			m_Eng->UpdateVoltagesAndCurrents(steps[cs.idx].box, steps[cs.idx + 1].box);
			break;
		case CompiledStep::VOLT_ONLY:
			m_Eng->UpdateVoltages(steps[cs.idx].box);
			break;
		case CompiledStep::CURR_ONLY:
			m_Eng->UpdateCurrents(steps[cs.idx].box);
			break;
		default:
			BlockedStep(steps[cs.idx], ts + steps[cs.idx].t);
			break;
		}
	}
}

void Engine_ThreadPool::BlockedPiece(const std::vector<Engine_Step>& steps, unsigned int ts)
{
	const std::vector<Engine_Extension*>& exts = m_Eng->m_Eng_exts;
	const size_t nSteps = steps.size();
	for (size_t i = 0; i < nSteps; )
	{
		if (i + 1 < nSteps && steps[i].volt && !steps[i + 1].volt && steps[i].t == steps[i + 1].t)
		{
			const Engine_Box& boxV = steps[i].box;
			const Engine_Box& boxI = steps[i + 1].box;
			Engine_Box hookI = boxI;
			for (int a = 0; a < 3; ++a)
				if (hookI.stop[a] + 1 == m_Eng->numLines[a])
					hookI.stop[a] = m_Eng->numLines[a];
			bool touched = false;
			for (size_t n = 0; n < exts.size(); ++n)
				if (exts[n]->TouchesBox(boxV) || exts[n]->TouchesBox(hookI))
				{
					touched = true;
					break;
				}
			if (!touched)
			{
				m_Eng->UpdateVoltagesAndCurrents(boxV, boxI);
				i += 2;
				continue;
			}
		}
		BlockedStep(steps[i], ts + steps[i].t);
		++i;
	}
}

void Engine_ThreadPool::BlockedStep(const Engine_Step& step, unsigned int ts)
{
	std::vector<Engine_Extension*>& exts = m_Eng->m_Eng_exts;
	// the order of the flat half step, restricted to the box
	if (step.volt)
	{
		for (int n=exts.size()-1; n>=0; --n)
			exts[n]->DoPreVoltageUpdatesBox(step.box, ts);
		m_Eng->UpdateVoltages(step.box);
		for (size_t n=0; n<exts.size(); ++n)
			exts[n]->DoPostVoltageUpdatesBox(step.box, ts);
		for (size_t n=0; n<exts.size(); ++n)
			exts[n]->Apply2VoltagesBox(step.box, ts);
	}
	else
	{
		// the extensions see the last line of an axis too, which has no current update but
		// gets their current hooks in the flat sweep: exactly one box per step reaches it
		Engine_Box hook = step.box;
		for (int a=0; a<3; ++a)
			if (hook.stop[a]+1==m_Eng->numLines[a])
				hook.stop[a] = m_Eng->numLines[a];
		for (int n=exts.size()-1; n>=0; --n)
			exts[n]->DoPreCurrentUpdatesBox(hook, ts);
		m_Eng->UpdateCurrents(step.box);
		for (size_t n=0; n<exts.size(); ++n)
			exts[n]->DoPostCurrentUpdatesBox(hook, ts);
		for (size_t n=0; n<exts.size(); ++n)
			exts[n]->Apply2CurrentBox(hook, ts);
	}
}

void Engine_ThreadPool::SyncSubGrids(unsigned int threadID, bool voltages)
{
	if (m_Grids.size()<2)
		return;
	m_IterateBarrier->wait();   // all grids done
	if (threadID==0)
		for (size_t g=m_Grids.size()-1; g-->0; )
		{
			if (voltages)
				m_Grids[g]->SyncSubGridVoltages();
			else
				m_Grids[g]->SyncSubGridCurrents();
		}
	m_IterateBarrier->wait();   // coupling done
}

// ----------------------------------------------------------------------------

Engine_ThreadPool::Engine_ThreadPool(Engine* eng, unsigned int numThreads)
{
	m_Eng = eng;
	m_thread_group = NULL;
	m_startBarrier = NULL;
	m_stopBarrier = NULL;
	m_IterateBarrier = NULL;
	m_iterTS = 0;
	m_Blocked = false;
	m_Active = -1;
	m_Trying = false;
	m_Trial = -1;
	m_TrialDir = 1;
	m_TrialSeconds = 0;
	m_TrialTS = 0;
	m_TrialRate = 0;
	m_TS_blocked = m_TS_flat = 0;
	m_max_numThreads = AvailableThreads();
	m_last_speed = 0;
	m_opt_speed = false;
	m_stopThreads = false;

	for (Engine* g=eng; g; g=g->GetSubGridEngine())
		m_Grids.push_back(g);

	if ((numThreads == 0) && (eng->DefaultThreads()>0))
		numThreads = std::min(eng->DefaultThreads(), m_max_numThreads);   // e.g. all physical cores
	else if (numThreads == 0)
	{
		m_opt_speed = true;
		numThreads = 1;
	}
	else if (numThreads > m_max_numThreads)
		numThreads = m_max_numThreads;
	m_numThreads = 0;

	ChangeNumThreads(numThreads);
}

Engine_ThreadPool::~Engine_ThreadPool()
{
	if (!m_Choice.candidates.empty() && (g_settings.GetVerboseLevel()>0))
		cout << "Multithreaded engine: " << m_TS_blocked << " timesteps in blocks, " << m_TS_flat << " flat" << endl;
	StopThreads();
	delete m_IterateBarrier;
	delete m_startBarrier;
	delete m_stopBarrier;
}

void Engine_ThreadPool::StopThreads()
{
	if (m_thread_group==NULL)
		return;
	m_thread_group->interrupt_all();
	m_thread_group->join_all(); // wait for termination
	delete m_thread_group;
	m_thread_group = NULL;
}

void Engine_ThreadPool::ChangeNumThreads(unsigned int numThreads)
{
	StopThreads();

	m_numThreads = numThreads;

	if (g_settings.GetVerboseLevel()>0)
		cout << "Multithreaded engine using " << m_numThreads << " threads. Utilization: (";

	// the plan of each grid; the utilization reported is the one of the engine itself
	m_Plans.clear();
	for (size_t g=0; g<m_Grids.size(); ++g)
	{
		Engine* eng = m_Grids[g];
		// the lines along x the operator updates: all, but on the outer grid of a cylindrical multi-grid not
		// those its sub-grid covers (they are interpolated from it)
		unsigned int one = 1;
		std::vector<unsigned int> start, stop;
		eng->Op->CalcStartStopLines(one, start, stop);
		const unsigned int first[3] = {start.empty() ? 0 : start[0], 0, 0};
		m_Plans.push_back(Engine_Plan::Flat(eng->numLines, m_numThreads, eng->GetSplitAxis(), first));
		if (g==0)
			m_numThreads = m_Plans[0].GetNumThreads();   // the engine itself may use fewer threads (few lines)
	}
	if (g_settings.GetVerboseLevel()>0)
	{
		const int a = m_Eng->GetSplitAxis();
		for (unsigned int n=0; n<m_numThreads; n++)
		{
			const Engine_Box& box = m_Plans[0].volt[n].front();
			cout << box.stop[a]-box.start[a] << ((n == m_numThreads-1) ? ")" : ";");
		}
	}
	if (g_settings.GetVerboseLevel()>0)
		cout << endl;

	// the blocked plans, on a single grid only: the start candidate, others and the flat sweep tried at the start
	m_Choice = Engine_BlockedChoice();
	const bool blocked = (m_Grids.size()==1) && m_Eng->BuildBlockedPlans(m_numThreads, m_Choice) && !m_Choice.candidates.empty();
	m_GraphCache.assign(m_Choice.candidates.size(), PieceGraph());
	m_GraphBuilt.assign(m_Choice.candidates.size(), 0);
	SetActive(blocked ? (int)m_Choice.start : -1);
	m_Trying = blocked && (m_Choice.trialSeconds>0);
	if (m_Trying)
		m_Eng->MarkTrialsStart();
	m_Trial = -1;
	m_TrialDir = 1;
	m_TrialSpeed.assign(m_Choice.candidates.size()+1, 0);
	m_TrialSeconds = 0;
	m_TrialTS = 0;
	m_TrialRate = 0;

	// every box of the plans must be one its engine can update: checked once here, not per update
	for (size_t g=0; g<m_Grids.size(); ++g)
		for (unsigned int t=0; t<m_Plans[g].GetNumThreads(); ++t)
		{
			for (const Engine_Box& box : m_Plans[g].volt[t])
				CheckPlanBox(m_Grids[g], box, false);
			for (const Engine_Box& box : m_Plans[g].curr[t])
				CheckPlanBox(m_Grids[g], box, true);
		}
	for (const std::vector<Engine_BlockedPlan>& plans : m_Choice.candidates)
	{
		// the workers pick the plan of k as plans[kmax-k] (BlockLength()): every k from kmax down to 2
		for (size_t i=0; i<plans.size(); ++i)
			if (plans[i].k != plans.front().k-i)
				throw std::logic_error("Engine_ThreadPool: a candidate of blocked plans without every k down to 2");
		if (plans.empty() || (plans.back().k!=2))
			throw std::logic_error("Engine_ThreadPool: a candidate of blocked plans without every k down to 2");
	}
	for (const std::vector<Engine_BlockedPlan>& plans : m_Choice.candidates)
		for (const Engine_BlockedPlan& plan : plans)
			for (const auto& phase : plan.phases)
				for (const auto& steps : phase)
					for (const Engine_Step& step : steps)
						CheckPlanBox(m_Eng, step.box, !step.volt);

	delete m_IterateBarrier;
	// make sure all threads are waiting
	m_IterateBarrier = new Engine_SpinBarrier(m_numThreads); // numThread workers
	for (unsigned int i=0; i<16; ++i)
		m_PhaseCursor[i].store(0, std::memory_order_relaxed);

	delete m_startBarrier;
	m_startBarrier = new boost::barrier(m_numThreads+1); // numThread workers + 1 controller

	delete m_stopBarrier;
	m_stopBarrier = new boost::barrier(m_numThreads+1); // numThread workers + 1 controller

	m_thread_group = new boost::thread_group();
	for (unsigned int n=0; n<m_numThreads; n++)
	{
		boost::thread *t = new boost::thread( Engine_ThreadPool_Worker(this,n) );
		m_thread_group->add_thread( t );
	}

	for (size_t g=0; g<m_Grids.size(); ++g)
		for (size_t n=0; n<m_Grids[g]->m_Eng_exts.size(); ++n)
			m_Grids[g]->m_Eng_exts.at(n)->SetNumberOfThreads(m_numThreads);
}

unsigned int Engine_ThreadPool::TrialChunk() const
{
	const unsigned int step = m_Blocked ? BlockedPlans().front().k : 1;
	if (m_Trial < 0)
		return std::max(step, 2u * step);   // short 2-block warmup
	// the first timed trial before m_TrialRate is known
	unsigned int n = std::max(16u, 2u * step);
	if (m_TrialRate>0)
	{
		// the rest of the trial running at its own speed so far, else at the speed of the one before; and a few
		// blocks at the start of a trial, where a single one on a large model times the switch more than the candidate
		const double rate = ((m_TrialTS>0) && (m_TrialSeconds>0)) ? m_TrialTS/m_TrialSeconds : m_TrialRate;
		const double rest = std::max(m_Choice.trialSeconds - m_TrialSeconds, 0.0);
		// in parts, so that Trial() can end one that is behind before its time is up
		n = (unsigned int)std::min(std::ceil(std::min(rest, 0.31*m_Choice.trialSeconds)*rate), 1e6);
		n = std::max(n, (m_TrialTS>0) ? step : 2*step);
	}
	// whole blocks: no flat step or short block at the end of each chunk
	return (n+step-1)/step*step;
}

void Engine_ThreadPool::IterateTS(unsigned int iterTS)
{
	// while trying, in chunks of about the rest of the trial: a trial must not last as long as
	// the caller's interval, which the processing sets and can be a long time on a large model
	while (iterTS>0)
	{
		const unsigned int n = m_Trying ? std::min(iterTS, TrialChunk()) : iterTS;
		iterTS -= n;

		const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
		for (unsigned int i=0; i<16; ++i)
			m_PhaseCursor[i].store(0, std::memory_order_relaxed);
		m_iterTS = n;
		m_startBarrier->wait(); // start the threads
		m_stopBarrier->wait(); // wait for the threads to finish <n> time steps
		if (m_Trying)
		{
			const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			if (seconds>0)
				m_TrialRate = n/seconds;
			Trial(n, seconds);
		}

		// the grids from their sub-grids, the innermost first
		for (size_t g=m_Grids.size()-1; g-->0; )
			m_Grids[g]->InterpolateFromSubGrid();
	}
}

void Engine_ThreadPool::NextInterval(float curr_speed)
{
	if (!m_opt_speed) return;
	if (curr_speed<m_last_speed)
	{
		ChangeNumThreads(m_numThreads-1);
		cout << "Multithreaded Engine: Best performance found using " << m_numThreads << " threads." << std::endl;
		m_opt_speed = false;
	}
	else if (m_numThreads<m_max_numThreads)
	{
		m_last_speed = curr_speed;
		ChangeNumThreads(m_numThreads+1);
	}
}

void Engine_ThreadPool::DoPreVoltageUpdates(Engine* eng, int threadID)
{
	//execute extensions in reverse order -> highest priority gets access to the voltages last
	for (int n=eng->m_Eng_exts.size()-1; n>=0; --n)
	{
		eng->m_Eng_exts.at(n)->DoPreVoltageUpdates(threadID);
		m_IterateBarrier->wait();
	}
}

void Engine_ThreadPool::DoPostVoltageUpdates(Engine* eng, int threadID)
{
	//execute extensions in normal order -> highest priority gets access to the voltages first
	for (size_t n=0; n<eng->m_Eng_exts.size(); ++n)
	{
		eng->m_Eng_exts.at(n)->DoPostVoltageUpdates(threadID);
		m_IterateBarrier->wait();
	}
}

void Engine_ThreadPool::Apply2Voltages(Engine* eng, int threadID)
{
	//execute extensions in normal order -> highest priority gets access to the voltages first
	for (size_t n=0; n<eng->m_Eng_exts.size(); ++n)
	{
		eng->m_Eng_exts.at(n)->Apply2Voltages(threadID);
		m_IterateBarrier->wait();
	}
}

void Engine_ThreadPool::DoPreCurrentUpdates(Engine* eng, int threadID)
{
	//execute extensions in reverse order -> highest priority gets access to the currents last
	for (int n=eng->m_Eng_exts.size()-1; n>=0; --n)
	{
		eng->m_Eng_exts.at(n)->DoPreCurrentUpdates(threadID);
		m_IterateBarrier->wait();
	}
}

void Engine_ThreadPool::DoPostCurrentUpdates(Engine* eng, int threadID)
{
	//execute extensions in normal order -> highest priority gets access to the currents first
	for (size_t n=0; n<eng->m_Eng_exts.size(); ++n)
	{
		eng->m_Eng_exts.at(n)->DoPostCurrentUpdates(threadID);
		m_IterateBarrier->wait();
	}
}

void Engine_ThreadPool::Apply2Current(Engine* eng, int threadID)
{
	//execute extensions in normal order -> highest priority gets access to the currents first
	for (size_t n=0; n<eng->m_Eng_exts.size(); ++n)
	{
		eng->m_Eng_exts.at(n)->Apply2Current(threadID);
		m_IterateBarrier->wait();
	}
}
