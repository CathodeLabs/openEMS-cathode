/*
*	Copyright (C) 2026 Sean Mollet (sean@malmoset.com)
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
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "engine_gpu.h"
#include "cell_model.h"
#include "gpu_cell_model.h"
#include "gpu_ext.h"
#include "gpu_backend.h"
#include "engine_subgrid.h"
#include "extensions/engine_extension.h"
#include "extensions/engine_ext_absorbing_bc.h"
#include "extensions/engine_ext_cylinder.h"
#include "extensions/operator_extension.h"

using std::cout;
using std::cerr;
using std::endl;

//! the most timesteps of a recording of the whole domain, and of a block on tiles in the cache (Engine_GPU::CacheTile())
static const unsigned int MAX_REPLAY_STEPS = 64;
static const unsigned int MAX_BLOCK_STEPS = 25;

//! \brief construct an Engine_GPU instance
//! it's the responsibility of the caller to free the returned pointer
Engine_GPU* Engine_GPU::New(const Operator* op, GPU_BackendLoader* loader, GPU_Backend* parent, const std::function<void()>& modelBuilt)
{
	Engine_GPU* e = new Engine_GPU(op, loader, parent);
	e->m_ModelBuilt = modelBuilt;
	try
	{
		e->Init();
	}
	catch (...)
	{
		delete e;
		throw;
	}
	return e;
}

Engine_GPU::Engine_GPU(const Operator* op, GPU_BackendLoader* loader, GPU_Backend* parent) : Engine(op)
{
	m_ParentBackend = parent;
	m_type = GPU;
	m_Loader = loader;
	m_Backend = NULL;
	m_SharedMemory = false;
	m_SnapshotsUsed = false;
	m_SnapshotGatherSet = false;
	m_FieldDFTUsed = false;
	m_DumpPath = 0;
	m_StaleVolt.stale = m_StaleCurr.stale = false;
	m_StaleVolt.full_this_batch = m_StaleCurr.full_this_batch = false;
	m_StaleVolt.full_last_batch = m_StaleCurr.full_last_batch = false;
}

Engine_GPU::~Engine_GPU()
{
	Reset();
}

bool Engine_GPU::NeedsExtension(const Operator_Extension* op_ext) const
{
	return !m_InitModel->IsFused(op_ext);
}

void Engine_GPU::Init()
{
	m_DumpPath = 0;
	if (const char* env = getenv("OPENEMS_GPU_DUMPS"))
	{
		const std::string path(env);
		m_DumpPath = (path=="snapshot") ? 1 : ((path=="host") ? 2 : 0);
		if (m_DumpPath)
			cout << "Engine_GPU: OPENEMS_GPU_DUMPS=" << path << ": field dumps " << (m_DumpPath==1 ? "without device sums" : "on the host") << endl;
	}
	// the cell model of the CPU engine along z (the ArrayNIJK layout); its fused extensions
	// (UPML, dispersive materials) are part of the main updates, their engine extensions go.
	// The memory peak as in Engine_CPU::Init(): the operator's coefficients go once the model
	// is built, the model is expanded and uploaded (and freed) before the host mirror comes
	const bool timing = getenv("OPENEMS_GPU_SETUP_TIMING")!=NULL;
	auto tick = std::chrono::steady_clock::now();
	auto lap = [&](const char* what) {
		const auto now = std::chrono::steady_clock::now();
		if (timing)
			cout << "Engine_GPU: setup, " << what << ": " << std::chrono::duration<double, std::milli>(now-tick).count() << " ms" << endl;
		tick = now;
	};
	CellModel model(Op);
	model.Analyse(true);
	lap("analysis");
	// OPENEMS_GPU_FAST_SETUP: the model for the device from the coefficients, without the runs of the CPU engine:
	// 1 on meshes of uniform line spacing, 2 (default) on graded ones too, 0 never; the runs where it can not (NoDirectBuild())
	std::unique_ptr<const GPU_CellModel> expanded;
	const char* fastEnv = getenv("OPENEMS_GPU_FAST_SETUP");
	const std::string fast = (fastEnv && *fastEnv) ? fastEnv : "2";
	if (fast!="0")
	{
		if ((fast!="1") && (fast!="2"))
			throw std::invalid_argument("OPENEMS_GPU_FAST_SETUP must be 0, 1 or 2");
		std::string why = m_ParentBackend ? "a sub-grid" : model.NoDirectBuild(fast=="2");
		if (why.empty())
		{
			expanded = GPU_CellModel::Direct(model, numLines);
			if (!expanded)
				why = "a coefficient is not a number";
		}
		if (!expanded && (g_settings.GetVerboseLevel()>0))
			cout << "Engine_GPU: no fast setup: " << why << endl;
		lap("direct build");
	}
	const bool verify = expanded && (getenv("OPENEMS_GPU_SETUP_VERIFY")!=NULL);
	if (!expanded || verify)
	{
		model.Build(2, 0, 1);
		lap("runs");
	}
	if (Op->GetDebugFlags() & Operator::debugOperator)
		model.Dump("cellmodel_dump");
	if (m_ModelBuilt)
	{
		m_ModelBuilt();
		m_ModelBuilt = nullptr;
	}
	lap("free coefficients");
	{
		if (!expanded || verify)
		{
			std::unique_ptr<const GPU_CellModel> runs(new GPU_CellModel(model, numLines));
			if (verify)
			{
				const std::string diff = expanded->Difference(*runs);
				if (!diff.empty())
					throw std::logic_error("Engine_GPU: the fast setup differs from the cell model in the " + diff);
				cout << "Engine_GPU: the fast setup is the same as the cell model" << endl;
			}
			else
				expanded = std::move(runs);
			lap("expansion");
		}
		m_NodeBytes = expanded->NodeBytes();
		// a sub-grid shares the device work stream of its parent grid; else the device may still be starting
		if (m_ParentBackend)
			m_Backend = m_ParentBackend->NewSubGridBackend();
		else if (m_Loader)
			m_Backend = m_Loader->Take();
		m_Loader = NULL;
		if (m_Backend==NULL)
			throw std::runtime_error("Engine_GPU::Init: no GPU backend");
		cout << "Create FDTD engine (GPU, backend: " << m_Backend->GetName() << ")" << endl;
		lap("wait for the device");
		if (!m_Backend->Init(Op, *expanded))
			throw std::runtime_error("Engine_GPU::Init: GPU backend initialization failed");
		lap("backend");
		expanded.reset();
	}
	lap("free expansion");
	// Shared buffers are the host mirror. Do not first allocate and discard a second set.
	FDTD_FLOAT* volt = m_Backend->GetShared(false);
	FDTD_FLOAT* curr = m_Backend->GetShared(true);
	m_SharedMemory = volt && curr;
	m_InitModel = &model;
	InitWithFields(m_SharedMemory ? volt : nullptr, m_SharedMemory ? curr : nullptr);
	m_InitModel = NULL;
	model.FreeFused();
	lap("fields and extensions");

	// every extension on the device (a device implementation of each, gpu_ext.h): the fields stay there
	std::string missing;
	for (Engine_Extension* eng_ext : m_Eng_exts)
	{
		GPU_Extension* gpu_ext = GPU_CreateExtension(eng_ext, m_Backend, numLines);
		if (gpu_ext)
			m_GPU_exts.push_back(gpu_ext);
		else
			missing += (missing.empty() ? "" : ", ") + eng_ext->GetExtensionName();
	}
	if (!missing.empty())
		throw std::runtime_error("Engine_GPU: no device implementation (gpu_ext.h) of the " + missing);
	m_BlockingPrepared = false;
}

void Engine_GPU::PrepareBlocking(unsigned int batch)
{
	// A recording belongs to just one schedule, with fixed bindings for every launch.
	if (m_Replay)
		m_Backend->DiscardBlock();
	m_Replay = false;
	if (m_WavefrontK)
		m_Backend->ReleaseWavefront();
	m_WavefrontK = 0;
	auto replayUnavailable = [this]() -> const char* {
		if (m_ParentBackend || m_SubGrid || !m_Backend->CanReplayBlock())
			return "block replay unavailable with this backend or configuration";
		for (const GPU_Extension* ext : m_GPU_exts)
			if (!ext->CanReplayBlock())
				return "block replay disabled for this model's extensions";
		return nullptr;
	};
	const char* replay = getenv("OPENEMS_GPU_REPLAY");
	const bool autoReplay = !replay || !*replay;
	if (!autoReplay && std::string(replay)!="0")
	{
		if (std::string(replay)!="1")
			throw std::invalid_argument("OPENEMS_GPU_REPLAY must be 0 or 1");
		if (const char* reason = replayUnavailable())
			cerr << "Engine_GPU: " << reason << endl;
		else
			m_Replay = true;
	}
	m_BlockRuns.clear();
	m_BlockCandidates.clear();
	m_Block = -1;
	m_Trial = -1;
	m_FlatSplit = false;
	// as Engine_CPU: tiles given (no trials then, unless asked for), or the cache size to choose them from
	std::vector< std::pair<unsigned int, unsigned int> > given;   // (k, W)
	const bool explicitTile = Engine_TilesFromEnv("OPENEMS_GPU_TBLOCK", given);
	const char* wfEnv = getenv("OPENEMS_GPU_WAVEFRONT");
	const bool wfEnabled = !wfEnv || std::string(wfEnv)!="0";
	if (wfEnabled && !explicitTile && !m_SubGrid && !m_ParentBackend &&
	    numLines[0]>=24 && numLines[1]>=24 && numLines[2]>=24 &&
	    ((uint64_t)numLines[0]*numLines[1]*numLines[2] >= 200000))
	{
		std::vector<GPU_WavefrontExcite> excites;
		std::vector<GPU_WavefrontProbe> probes;
		bool allOk = true;
		for (const GPU_Extension* ext : m_GPU_exts)
			if (!ext->CollectWavefront(excites, probes))
			{
				allOk = false;
				break;
			}
		if (allOk)
		{
			m_WavefrontK = m_Backend->PrepareWavefront(excites, probes);
			if (m_WavefrontK >= 2)
			{
				m_BlockCandidates.clear();
				m_Block = -1;
				m_Trial = -1;
				m_TrialSeconds = 0;
				m_Fused = false;
				if (g_settings.GetVerboseLevel()>0)
					cout << "Engine_GPU: multi-step 2.5D wavefront enabled (K=" << m_WavefrontK << ", block=" << 2*m_WavefrontK << " steps)" << endl;
				return;
			}
		}
	}
	const double seconds = m_SharedMemory ? 0.04 : 0.3;
	m_TrialSeconds = Engine_NumberFromEnv("OPENEMS_GPU_TRIAL", given.empty() ? seconds : 0, true);
	// tiles of whole planes, cut along x (wM the lines of y), and tiles cut along x and y as well, for planes too large for
	// the cache: those do not grow with the cross-section. Not along y with a cylinder (its hooks need the whole alpha
	// axis, y; cutting z, the fast axis, instead was slower than whole planes, measured at 100 and 200 million cells)
	// or a local absorber normal to y
	const int S = 0, M = 1;
	bool cutM = true;
	for (size_t n=0; n<m_Eng_exts.size(); ++n)
		if (dynamic_cast<const Engine_Ext_Cylinder*>(m_Eng_exts[n]))
			cutM = false;
	struct Tile {unsigned int k, wS, wM;};
	std::vector<Tile> tiles;
	std::string why;
	if (explicitTile && given.empty())
		why = "OPENEMS_GPU_TBLOCK=0";
	else if (m_SubGrid || m_ParentBackend)
		why = "a cylindrical multi-grid";
	// a local absorber needs its sheet and the next line along its normal in one box
	// (Engine_CPU blocks along its normal instead, Engine_CPU::ChooseLayout())
	for (size_t n=0; n<m_Eng_exts.size() && why.empty(); ++n)
		if (const Engine_Ext_Absorbing_BC* abc = dynamic_cast<const Engine_Ext_Absorbing_BC*>(m_Eng_exts[n]))
		{
			if (abc->GetNormalAxis()==S)
				why = "a local absorber normal to x";
			else if (abc->GetNormalAxis()==M)
				cutM = false;
		}
	if (why.empty())
		for (const std::pair<unsigned int, unsigned int>& t : given)
			tiles.push_back(Tile{t.first, t.second, cutM ? t.second : numLines[M]});

	std::string skipFused;   // why the fused step is not worth trying
	if (why.empty() && !explicitTile)
	{
		// the tile: what the main updates read of its lines (GPU_CellModel::NodeBytes()) in the last-level cache. Of
		// its size, if the backend tells it (or OPENEMS_GPU_CACHE): whole planes in 1/2, 3/4 and all of it, square
		// tiles in 1/8, 1/4 and 1/2 (they drift along two axes, measured: smaller ones faster); otherwise use a range of sizes.
		// The trials keep the fastest
		const double MiB = 1048576.0;
		std::string source;
		double cache = (double)m_Backend->CacheBytes(source);
		if (const double mib = Engine_NumberFromEnv("OPENEMS_GPU_CACHE", 0, false))
		{
			cache = mib*MiB;
			if (!std::isfinite(cache))
				throw std::invalid_argument("OPENEMS_GPU_CACHE is too large to represent in bytes");
			source = "OPENEMS_GPU_CACHE";
		}
		const double line = (double)numLines[2]*m_NodeBytes;   // along z, which every tile spans
		// Without a reported cache size on shared memory, start near the middle of the useful
		// range. Keep the wider search if even a two-timestep tile (5 planes) will not fit.
		const bool compact = m_SharedMemory && cache==0 && 5*line*numLines[M]<=48*MiB;
		std::vector<double> planeBudgets, squareBudgets;
		if (cache>0)
		{
			planeBudgets = {0.5*cache, 0.75*cache, cache};
			squareBudgets = {0.125*cache, 0.25*cache, 0.5*cache};
		}
		else if (compact)
		{
			planeBudgets = {24*MiB, 12*MiB, 48*MiB};
			squareBudgets = {10*MiB};
		}
		else
			for (double mib=8; mib<=256; mib*=2)
			{
				planeBudgets.push_back(mib*MiB);
				squareBudgets.push_back(mib*MiB/4);
			}
		if (g_settings.GetVerboseLevel()>0)
		{
			if (cache>0)
				cout << "Engine_GPU: last-level cache " << cache/MiB << " MiB, " << source << endl;
			else if (compact)
				cout << "Engine_GPU: shared memory, tiles for 10 to 48 MiB" << endl;
			else
				cout << "Engine_GPU: last-level cache unknown, tiles for 8 to 256 MiB" << endl;
		}
		const unsigned int maxK = m_SharedMemory ? 13u : 8u;
		auto add = [&](std::vector<Tile>& list, unsigned int wS, unsigned int wM) {
			const unsigned int k = std::min(maxK, (std::min(wS, wM)>0) ? (std::min(wS, wM)-1)/2 : 0);
			const unsigned int count = Engine_BlockedPlan::TileCount(numLines[S], wS)*Engine_BlockedPlan::TileCount(numLines[M], wM);
			if ((k>=2) && (count>=2) && (list.empty() || (list.back().wS!=wS)))
				list.push_back(Tile{k, wS, wM});
		};
		std::vector<Tile> planes, squares;
		for (double bytes : planeBudgets)
			add(planes, (unsigned int)std::min<double>(numLines[S], bytes/(line*numLines[M])), numLines[M]);
		// On shared memory, a square can win even where whole planes hold 8 timesteps.
		if (cutM && (compact || planes.empty() || (planes.back().k<8)))
			for (double bytes : squareBudgets)
			{
				const unsigned int w = (unsigned int)std::min<double>(numLines[M], std::sqrt(bytes/line));
				if ((w<numLines[M]) && (!compact || planes.empty() || (w<=numLines[S]/3)))
				{
					// TileBorders gives the last tile the remainder on both axes. On shared
					// memory split more evenly so the oversized corner stays in cache.
					auto fit = [w, compact](unsigned int n) {
						if (!compact || !w || w>n/2)
							return w;
						const unsigned int tiles = (unsigned int)(((uint64_t)n + w/2)/w);
						const unsigned int width = n/tiles;
						// Align to groups of four lines without cutting the eight-step depth.
						return width>=20 ? width/4*4 : w;
					};
					add(squares, fit(numLines[S]), fit(numLines[M]));
				}
			}
		// Smaller grids may offer just one plane tile. Also try four nearly
		// equal quadrants, aligning their interior borders to four lines.
		if (compact && cutM && planes.size()==1 && squares.empty() && m_TrialSeconds>0)
			add(squares, numLines[S]/8*4, numLines[M]/8*4);
		// Start the short search with a plane tile, the wide search with the middle square if any.
		if (compact)
			tiles.swap(planes);
		if (!squares.empty())
		{
			const size_t mid = squares.size()/2;
			tiles.push_back(squares[mid]);
			squares.erase(squares.begin()+mid);
		}
		tiles.insert(tiles.end(), squares.begin(), squares.end());
		tiles.insert(tiles.end(), planes.begin(), planes.end());
		// A cache-resident grid needs no spatial split. Replay a full processing
		// interval without competing with the user's overrides.
		auto specified = [](const char* name) {const char* value = getenv(name); return value && *value;};
		const bool fits = cache>0 && line*numLines[S]*numLines[M]<=cache;
		const bool automatic = !specified("OPENEMS_GPU_TRIAL") && !specified("OPENEMS_GPU_FUSED") && !specified("OPENEMS_GPU_CACHE");
		const bool replayable = m_Replay || (autoReplay && !m_SharedMemory && !replayUnavailable());
		CacheTileSize deep;
		if (fits && automatic && replayable)
		{
			m_Replay = true;
			// A single startup step (e.g. a Dirac pulse) does not predict later batches.
			tiles.assign(1, Tile{batch>1 ? std::min(batch, MAX_REPLAY_STEPS) : 16u, numLines[S], numLines[M]});
			m_TrialSeconds = 0;
			skipFused = "full-domain block replay";
		}
		else if (automatic && replayable && CacheTile(numLines, line, cache, cutM, batch, deep))
		{
			// a recording has no launch overhead, so the deepest tile the cache holds wins without trials
			m_Replay = true;
			tiles.assign(1, Tile{deep.k, deep.wS, deep.wM});
			m_TrialSeconds = 0;
			skipFused = "block replay on tiles in the cache";
		}
		else if (tiles.empty())
			why = "the model fits the cache, or the smallest tile is too large for it";
		// a tile of the full depth streams the fields once per 8 timesteps, the fused step once per timestep:
		// with the cache known to hold one, the fused step cannot win, so neither its memory nor its trial
		else if ((cache>0) && std::any_of(tiles.begin(), tiles.end(), [](const Tile& t) {return t.k>=8;}))
		{
			skipFused = "the cache holds tiles of 8 timesteps";
			// A discrete GPU can reuse the full grid without the extra tile launches.
			if (fits && !m_SharedMemory && !m_Replay && !specified("OPENEMS_GPU_TRIAL"))
				why = skipFused = "the model fits the cache";
		}
	}
	PrepareFused(skipFused);
	// the flat sweep: the fused step against the two updates, unless OPENEMS_GPU_FUSED=1 asks for it
	m_FlatTrial = m_Fused && !m_FusedForced;
	if (!why.empty())
	{
		if (g_settings.GetVerboseLevel()>0)
			cout << "Engine_GPU: no temporal blocking: " << why << endl;
		if (m_FlatTrial && (m_TrialSeconds>0))
		{
			if (g_settings.GetVerboseLevel()>0)
				cout << "Engine_GPU: trying the fused step and the two updates" << endl;
			StartTrials();
		}
		return;
	}
	for (const Tile& t : tiles)
	{
		std::vector<Engine_BlockedPlan> plans;
		for (unsigned int k=t.k; k>=2; --k)
			plans.push_back(Engine_BlockedPlan::Parallelograms(numLines, S, M, t.wS, t.wM, k));
		m_BlockCandidates.push_back(plans);
	}
	if (g_settings.GetVerboseLevel()>0)
	{
		cout << "Engine_GPU: temporal blocking along " << (char)('x'+S) << " and " << (char)('x'+M) << ", tiles to try (timesteps:lines)";
		for (size_t c=0; c<tiles.size(); ++c)
		{
			const Engine_BlockedPlan& plan = m_BlockCandidates[c].front();
			cout << " " << c+1 << ") " << tiles[c].k << ":" << tiles[c].wS << "x" << std::min(tiles[c].wM, numLines[M]) << " ("
			     << plan.tiles[0] << "x" << plan.tiles[1] << " tiles)";
		}
		cout << (m_TrialSeconds>0 ? (m_FlatTrial ? ", the fused step and the two updates" : ", and the flat sweep") : "") << endl;
	}
	m_Block = 0;
	if ((m_TrialSeconds<=0) && m_Fused)
	{
		// a tile without trials: the flat steps are rare
		m_Backend->ReleaseFused();
		m_Fused = false;
	}
	if (m_TrialSeconds>0)
		StartTrials();
}

bool Engine_GPU::CacheTile(const unsigned int lines[3], double lineBytes, double cache, bool cutY, unsigned int batch, CacheTileSize& tile)
{
	// The estimated time per timestep and node, 1 for an update in the cache: a block streams the fields once from the
	// device memory, and a launch costs as much as some 30000 nodes (measured on an RTX 4070 Ti SUPER)
	const double STREAM = 1.3, LAUNCH = 30000;
	const double nodes = (double)lines[0]*lines[1]*lines[2];
	double best = 1.6;   // not clearly better than the other ways to run: the trials decide
	bool found = false;
	for (unsigned int nx=1; nx<=lines[0]/5; ++nx)
		for (unsigned int ny=1; ny<=(cutY ? std::max(lines[1]/5, 1u) : 1u); ++ny)
		{
			if (nx*ny<2)
				continue;
			// equal tiles, the last one takes the remainder
			const unsigned int wx = lines[0]/nx, wy = lines[1]/ny;
			unsigned int kmax = MAX_BLOCK_STEPS;
			if (nx>1)
				kmax = std::min(kmax, (wx-1)/2);
			if (ny>1)
				kmax = std::min(kmax, (wy-1)/2);
			// a tile drifts by a line per timestep: all of its way has to stay in the cache
			auto fits = [&](unsigned int k) {
				const double x = std::min(lines[0], lines[0] - (nx-1)*wx + k), y = std::min(lines[1], lines[1] - (ny-1)*wy + k);
				return x*y*lineBytes<=0.9*cache;
			};
			while ((kmax>=2) && !fits(kmax))
				--kmax;
			if (kmax<2)
				continue;
			// the batch in equal blocks
			unsigned int k = kmax;
			if (batch>1)
			{
				const unsigned int blocks = (batch + kmax - 1)/kmax;
				k = std::max(2u, (batch + blocks - 1)/blocks);
			}
			const double time = 1 + STREAM/k + LAUNCH*2*nx*ny/nodes;
			if (time<best)
			{
				best = time;
				tile = CacheTileSize{k, wx, wy};
				found = true;
			}
		}
	return found;
}

void Engine_GPU::StartTrials()
{
	if (m_Replay)
		m_Backend->DiscardBlock();
	MarkTrialsStart();
	m_Trial = 0;
	m_TrialSteps = 0;
	m_TrialSpeed.assign(m_BlockCandidates.size() + 1 + (m_FlatTrial ? 1 : 0), 0);
	m_TrialTime = 0;
	m_TrialMark = -1;
	m_TrialWarm = true;
	m_Block = m_BlockCandidates.empty() ? -1 : 0;
	m_FlatSplit = false;
}

void Engine_GPU::PrepareFused(const std::string& skip)
{
	m_Fused = false;
	const char* env = getenv("OPENEMS_GPU_FUSED");
	m_FusedForced = env && (std::string(env)=="1");
	if ((env && (std::string(env)=="0")) || m_SubGrid || m_ParentBackend)
		return;
	if (!skip.empty() && !m_FusedForced)
	{
		if (g_settings.GetVerboseLevel()>0)
			cout << "Engine_GPU: no fused step: " << skip << endl;
		return;
	}
	// the currents that wait for the hooks between the main updates: those the hooks read or
	// write, and those whose curl reads a voltage they write (the voltages at the node and
	// above: a current of node i reads the voltages at i, i+sx, i+sy and i+sz)
	std::vector<uint64_t> volt, late;
	for (const GPU_Extension* ext : m_GPU_exts)
		if (!ext->MidStepNodes(volt, late))
		{
			if (g_settings.GetVerboseLevel()>0)
				cout << "Engine_GPU: no fused step: an extension does not tell the nodes of its hooks" << endl;
			return;
		}
	const uint64_t sz = 1, sy = numLines[2], sx = (uint64_t)numLines[1]*numLines[2];
	for (uint64_t v : volt)
	{
		late.push_back(v);
		if (v/sx > 0)
			late.push_back(v-sx);
		if ((v/sy)%numLines[1] > 0)
			late.push_back(v-sy);
		if (v%numLines[2] > 0)
			late.push_back(v-sz);
	}
	std::sort(late.begin(), late.end());
	late.erase(std::unique(late.begin(), late.end()), late.end());
	m_Fused = m_Backend->PrepareFused(late);
	if (m_Fused && (g_settings.GetVerboseLevel()>0))
		cout << "Engine_GPU: fused step, " << late.size() << " late currents" << endl;
}

template <typename Update>
void Engine_GPU::DeviceHalfStep(bool currents, const Engine_Box& box, unsigned int ts, Update update)
{
	// the extensions see the last line of an axis too, which has no current update (as Engine_ThreadPool::BlockedStep())
	Engine_Box hook = box;
	if (currents)
		for (int a=0; a<3; ++a)
			if (hook.stop[a]+1==numLines[a])
				hook.stop[a] = numLines[a];
	for (size_t n=m_GPU_exts.size(); n-->0; )
		m_GPU_exts[n]->Hook(currents, GPU_PRE, hook, ts);
	update();
	for (GPU_Extension* ext : m_GPU_exts)
		ext->Hook(currents, GPU_POST, hook, ts);
	for (GPU_Extension* ext : m_GPU_exts)
		ext->Hook(currents, GPU_APPLY, hook, ts);
}

void Engine_GPU::FusedStep()
{
	DeviceHalfStep(false, Domain(), numTS, [this]() {m_Backend->FusedUpdate();});
	DeviceHalfStep(true, Domain(), numTS, [this]() {m_Backend->SeamUpdate();});
}

unsigned int Engine_GPU::BlockLength(unsigned int left, unsigned int kmax) const
{
	kmax = std::min(left, kmax);
	unsigned int k = 0;
	while (k<kmax)
	{
		bool flat = false;
		for (const GPU_Extension* ext : m_GPU_exts)
			flat = flat || ext->NeedsFlatStep(numTS+k);
		if (flat)
			break;
		++k;
	}
	return k;
}

void Engine_GPU::RunBlock(const Engine_BlockedPlan& plan)
{
	auto submit = [&]() {
		for (const std::vector< std::vector<Engine_Step> >& phase : plan.phases)
			for (const Engine_Step& step : phase.at(0))
				BlockedStep(step, numTS + step.t);
	};
	// After trials the winning plan is fixed and the fused buffers are released.
	// BlockLength already excludes the host-side periodic checks.
	// A recording costs about as much as two runs: only for a length that comes back.
	if (m_BlockRuns.size()<=plan.k)
		m_BlockRuns.resize(plan.k+1, 0);
	if (m_Replay && m_Block>=0 && m_Trial<0 && !m_Fused && (++m_BlockRuns[plan.k]>=2 || &plan==&m_BlockCandidates[m_Block].front()))
	{
		if (m_Backend->ReplayBlock(numTS, plan.k, submit))
			m_ReplaySteps += plan.k;
		else
		{
			cerr << "Engine_GPU: block replay unavailable: direct launches for remaining blocks" << endl;
			m_Replay = false;
			submit();
		}
	}
	else
		submit();
	for (unsigned int t=0; t<plan.k; ++t)
		NextTimestep();
}

void Engine_GPU::BlockedStep(const Engine_Step& step, unsigned int ts)
{
	if (step.volt)
		DeviceHalfStep(false, step.box, ts, [&]() {m_Backend->UpdateVoltages(step.box);});
	else
		DeviceHalfStep(true, step.box, ts, [&]() {m_Backend->UpdateCurrents(step.box);});
}

static double WallSeconds()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void Engine_GPU::TrialClock(bool run)
{
	if ((m_Trial<0) || (run==(m_TrialMark>=0)))
		return;
	m_Backend->Synchronize();
	const double now = WallSeconds();
	if (run)
		m_TrialMark = now;
	else
	{
		m_TrialTime += now - m_TrialMark;
		m_TrialMark = -1;
	}
}

void Engine_GPU::TrialProgress(unsigned int steps)
{
	if (m_Trial<0)
		return;
	if (m_TrialWarm)
	{
		// the first steps of a candidate are not timed (the warm-up of its kernels and caches)
		m_Backend->Synchronize();
		m_TrialMark = WallSeconds();
		m_TrialTime = 0;
		m_TrialSteps = m_TrialNextSync = 0;
		m_TrialWarm = false;
		return;
	}
	m_TrialSteps += steps;
	// Bound the work in the asynchronous queue. On shared memory, waiting after
	// each flat step charges it a whole command buffer, but a tile only one per
	// block. Time up to 5 ms together instead, from the speed measured so far.
	if (m_TrialSteps<m_TrialNextSync)
		return;
	m_Backend->Synchronize();
	const double elapsed = m_TrialTime + WallSeconds()-m_TrialMark;
	if (elapsed<m_TrialSeconds)
	{
		if (m_SharedMemory && elapsed>0)
		{
			const double next = std::min(0.005, m_TrialSeconds-elapsed);
			m_TrialNextSync = m_TrialSteps + (unsigned int)std::min(64.0, m_TrialSteps*next/elapsed);
		}
		return;
	}
	m_TrialMark = -1;
	m_TrialSpeed[m_Trial] = m_TrialSteps/std::max(elapsed, 1e-9);
	++m_Trial;
	m_TrialTime = 0;
	m_TrialWarm = true;
	// the candidates: the tiles, the flat sweep (the fused step, if prepared), the two updates (m_FlatTrial)
	const int tiles = m_BlockCandidates.size();
	if (m_Trial<(int)m_TrialSpeed.size())
	{
		m_TrialMark = WallSeconds();
		m_Block = (m_Trial<tiles) ? m_Trial : -1;
		m_FlatSplit = (m_Trial==tiles+1);
		return;
	}
	// all tried: the fastest
	int best = 0;
	for (size_t c=1; c<m_TrialSpeed.size(); ++c)
		if (m_TrialSpeed[c]>m_TrialSpeed[best])
			best = c;
	m_Block = (best<tiles) ? best : -1;
	m_Trial = -1;
	m_FlatSplit = false;
	MarkTrialsEnd();
	if (m_Fused && ((m_Block>=0) || (best==tiles+1)))
	{
		// the memory of the fused step back (the flat steps of the blocked runs are rare)
		m_Backend->ReleaseFused();
		m_Fused = false;
	}
	if (g_settings.GetVerboseLevel()>0)
	{
		const double cells = (double)numLines[0]*numLines[1]*numLines[2]/1e6;
		auto name = [&](int c) {
			if (c<tiles)
				return "tile " + std::to_string(c+1);
			if (!m_FlatTrial)
				return std::string("the flat sweep");
			return std::string((c==tiles) ? "the fused step" : "the two updates");
		};
		cout << "Engine_GPU: tried";
		for (size_t c=0; c<m_TrialSpeed.size(); ++c)
			cout << (c ? ", " : " ") << name(c) << " " << (int)(m_TrialSpeed[c]*cells) << " MC/s";
		cout << "; running " << name(best) << endl;
	}
}

void Engine_GPU::ClearGPUExtensions()
{
	for (size_t n=0; n<m_GPU_exts.size(); ++n)
		delete m_GPU_exts.at(n);
	m_GPU_exts.clear();
	m_History = NULL;
	m_HistoryView = false;
	m_HistoryRows[0].clear();
	m_HistoryRows[1].clear();
}

bool Engine_GPU::StartHistory(const std::function<void()>& probe, unsigned int window)
{
	const size_t MAX_VALUES = 1024;   // a longer list costs more than the batches it saves
	const char* env = getenv("OPENEMS_GPU_HISTORY");
	if ((env && (std::string(env)=="0")) || m_BlockingPrepared || m_ParentBackend || m_SubGrid || m_SharedMemory || (window<2))
		return false;
	std::vector<uint64_t> flat[2];
	m_HistoryCollect = flat;
	try
	{
		probe();
	}
	catch (...)
	{
		m_HistoryCollect = NULL;
		throw;
	}
	m_HistoryCollect = NULL;
	for (std::vector<uint64_t>& v : flat)
	{
		std::sort(v.begin(), v.end());
		v.erase(std::unique(v.begin(), v.end()), v.end());
	}
	const size_t count = flat[0].size() + flat[1].size();
	if ((count==0) || (count>MAX_VALUES))
		return false;
	PrepareBlocking(window);
	m_BlockingPrepared = true;
	if (m_WavefrontK)
		return false;
	m_HistoryLength = window;
	m_History = new GPU_Ext_History(m_Backend, numLines, flat, window);
	m_GPU_exts.push_back(m_History);
	for (int f=0; f<2; ++f)
		for (size_t n=0; n<flat[f].size(); ++n)
			m_HistoryRows[f][flat[f][n]] = m_History->Row(f==1, n);
	m_HistoryHost.assign(count*window, 0);
	if (g_settings.GetVerboseLevel()>0)
		cout << "Engine_GPU: " << count << " probe values recorded on the device, up to " << window << " timesteps per batch" << endl;
	return true;
}

void Engine_GPU::ViewHistory(unsigned int ts)
{
	if (!m_History || (ts<=m_HistoryStart) || (ts>numTS) || (numTS-m_HistoryStart>m_HistoryLength))
		throw std::logic_error("Engine_GPU::ViewHistory: timestep " + std::to_string(ts) + " is not recorded");
	m_HistoryTS = ts;
	m_HistoryView = true;
}

bool Engine_GPU::ReadHistory(bool currents, unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT& value) const
{
	const uint64_t flat = (((uint64_t)n*numLines[0] + x)*numLines[1] + y)*numLines[2] + z;
	if (m_HistoryCollect)
	{
		m_HistoryCollect[currents].push_back(flat);
		value = 0;
		return true;
	}
	const auto it = m_HistoryRows[currents].find(flat);
	if (it!=m_HistoryRows[currents].end())
	{
		value = m_HistoryHost[it->second*m_HistoryLength + (m_HistoryTS-1)%m_HistoryLength];
		return true;
	}
	if (m_HistoryTS!=numTS)
		throw std::logic_error("Engine_GPU: a probe reads a field value it did not announce");
	return false;
}

void Engine_GPU::Reset()
{
	if (m_Replay && g_settings.GetVerboseLevel()>0)
		cout << "Engine_GPU: replayed steps " << m_ReplaySteps << " of " << numTS
		     << (m_ReplaySteps ? "" : " (no eligible full block after trials)") << endl;
	m_Replay = false;
	m_ReplaySteps = 0;
	// the sub-grid backend shares the work stream of ours, the coupling refers to both
	ClearSubGrid();
	// the device extensions refer to the backend and to the engine extensions
	ClearGPUExtensions();
	delete m_Backend;
	m_Backend = NULL;
	Engine::Reset();
}

void Engine_GPU::VoltagesToHost()
{
	if (m_SharedMemory)
	{
		if (m_StaleVolt.stale || m_StaleCurr.stale)
			m_Backend->Synchronize();
		m_StaleVolt.stale = false;
		m_StaleCurr.stale = false;
		return;
	}
	m_Backend->Download(false, *volt_ptr);
	m_StaleVolt.stale = false;
	m_StaleVolt.lines.clear();
}

void Engine_GPU::CurrentsToHost()
{
	if (m_SharedMemory)
	{
		if (m_StaleVolt.stale || m_StaleCurr.stale)
			m_Backend->Synchronize();
		m_StaleVolt.stale = false;
		m_StaleCurr.stale = false;
		return;
	}
	m_Backend->Download(true, *curr_ptr);
	m_StaleCurr.stale = false;
	m_StaleCurr.lines.clear();
}

FDTD_FLOAT Engine_GPU::GetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	FDTD_FLOAT value;
	if ((m_HistoryView || m_HistoryCollect) && ReadHistory(false, n, x, y, z, value))
		return value;
	if (m_StaleVolt.stale)
		return ReadStale(false, n, x, y, z);
	return Engine::GetVolt(n, x, y, z);
}

FDTD_FLOAT Engine_GPU::GetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	FDTD_FLOAT value;
	if ((m_HistoryView || m_HistoryCollect) && ReadHistory(true, n, x, y, z, value))
		return value;
	if (m_StaleCurr.stale)
		return ReadStale(true, n, x, y, z);
	return Engine::GetCurr(n, x, y, z);
}

// Reading a z-line takes about the latency of a transfer, the whole field (24 bytes
// per node) a lot longer. Probes read a few lines per batch, dumps all of them.
static const size_t MAX_STALE_LINES = 256;

FDTD_FLOAT Engine_GPU::ReadStale(bool currents, unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	Engine_GPU* self = const_cast<Engine_GPU*>(this);   // the host mirror is a cache of the device fields
	if (m_SharedMemory)
	{
		self->m_Backend->Synchronize();
		self->m_StaleVolt.stale = false;
		self->m_StaleCurr.stale = false;
		return currents ? Engine::GetCurr(n, x, y, z) : Engine::GetVolt(n, x, y, z);
	}
	StaleField& field = currents ? m_StaleCurr : m_StaleVolt;
	const size_t key = ((size_t)n*numLines[0] + x)*numLines[1] + y;
	std::unordered_map<size_t, std::vector<FDTD_FLOAT>>::const_iterator it = field.lines.find(key);
	if (it!=field.lines.end())
		return it->second.at(z);

	if (!field.full_last_batch && (field.lines.size()<MAX_STALE_LINES))
	{
		std::vector<FDTD_FLOAT> line(numLines[2]);
		m_Backend->DeviceDownload(line.data(), m_Backend->DeviceField(currents) + key*numLines[2], numLines[2]*sizeof(FDTD_FLOAT));
		const FDTD_FLOAT value = line.at(z);
		field.lines[key].swap(line);
		return value;
	}

	// many lines: the whole field
	if (currents)
		self->CurrentsToHost();
	else
		self->VoltagesToHost();
	field.full_this_batch = true;
	return currents ? Engine::GetCurr(n, x, y, z) : Engine::GetVolt(n, x, y, z);
}

void Engine_GPU::MarkStale(StaleField& field)
{
	// a batch that read the whole field is likely followed by another one (e.g. dumps)
	field.full_last_batch = field.full_this_batch;
	field.full_this_batch = false;
	field.stale = true;
	field.lines.clear();
}

bool Engine_GPU::SnapshotFields(const FDTD_FLOAT* &volt, const FDTD_FLOAT* &curr)
{
	if (m_DumpPath>=2)
		return false;
	// not for a sub-grid: the dumps read the base grid, which FinishBatch() gave the
	// sub-grid fields on the work stream before
	if (m_ParentBackend)
		return false;
	// A snapshot has a fixed cost (a separate command buffer or stream, the background thread), which
	// small grids with short batches between dumps do not recover (e.g. 69k cells dumped
	// every few timesteps: twice the engine time). The copy itself scales with the grid,
	// like the timesteps between the dumps.
	if ((size_t)numLines[0]*numLines[1]*numLines[2] < 512*1024)
		return false;
	if (CanSnapshotGather() && !m_SnapshotGatherSet)
	{
		// once: without enough device memory the backend has no snapshots
		m_Backend->SetSnapshotGather(m_SnapshotGather[0], m_SnapshotGather[1]);
		m_SnapshotGatherSet = true;
		std::vector<Engine_GatherRegion>().swap(m_SnapshotGather[0]);
		std::vector<Engine_GatherRegion>().swap(m_SnapshotGather[1]);
	}
	if (!m_Backend->SnapshotFields(volt, curr))
		return false;
	if (!m_SnapshotsUsed && (g_settings.GetVerboseLevel()>1))
		cout << "Engine_GPU: field dumps from snapshots of the fields" << endl;
	m_SnapshotsUsed = true;
	return true;
}

void Engine_GPU::WaitSnapshot() const
{
	m_Backend->WaitSnapshot();
}

bool Engine_GPU::CanSnapshotGather() const
{
	if (m_ParentBackend || (m_DumpPath>=2))
		return false;
	return m_Backend->CanSnapshotGather();
}

bool Engine_GPU::AddSnapshotGather(bool h_field, const Engine_GatherRegion& region, size_t& offset)
{
	if (m_SnapshotGatherSet || !CanSnapshotGather())
		return false;
	const int f = h_field ? 1 : 0;
	// Time and frequency dumps of the same region can read the same raw samples.
	offset = 0;
	for (const Engine_GatherRegion& prior : m_SnapshotGather[f])
	{
		bool same = true;
		for (int n=0; n<3 && same; ++n)
			same = std::equal(prior.lines[n], prior.lines[n]+3, region.lines[n]);
		if (same)
			return true;
		offset += prior.Size();
	}
	m_SnapshotGather[f].push_back(region);
	return true;
}

int Engine_GPU::AddFieldDFT(bool h_field, const Engine_GatherRegion& region, unsigned int count)
{
	if (m_DumpPath>=1)
		return -1;
	const int id = m_Backend->AddFieldDFT(h_field, region, count);
	if ((id>=0) && !m_FieldDFTUsed)
	{
		if (g_settings.GetVerboseLevel()>1)
			cout << "Engine_GPU: frequency domain dumps accumulated on the device" << endl;
		m_FieldDFTUsed = true;
	}
	return id;
}

void Engine_GPU::UpdateHostMirror()
{
	if (m_StaleVolt.stale)
		VoltagesToHost();
	if (m_StaleCurr.stale)
		CurrentsToHost();
}

bool Engine_GPU::IterateTS(unsigned int iterTS)
{
	// at the first call: a sub-grid is attached after Init() (Operator_CylinderMultiGrid::CreateEngine())
	if (!m_BlockingPrepared)
	{
		PrepareBlocking(iterTS);
		m_BlockingPrepared = true;
	}
	m_HistoryStart = numTS;
	m_EnergyValid = false;
	TrialClock(true);
	unsigned int done = 0;
	while (done<iterTS)
	{
		if (m_WavefrontK>=2)
		{
			const unsigned int rem = iterTS - done;
			if (rem>=4)
			{
				const unsigned int avail = BlockLength(rem, rem);
				unsigned int wfSteps = 0;
				if (m_WavefrontK >= 4)
					wfSteps = (avail >= 4) ? avail : 0;
				else if (m_WavefrontK == 3)
				{
					// Prefer pure K=3 even passes (6, 12, 18, ...) + 1 flat over an extra pair of K=2 passes when avail % 6 == 1
					if (avail >= 6 && (avail % 6 == 1))
						wfSteps = avail - 1;
					else if (avail >= 4)
						wfSteps = avail;
				}
				else
					wfSteps = (avail / 4) * 4;
				if (wfSteps>=4)
				{
					m_Backend->RunWavefront(numTS, wfSteps);
					for (unsigned int t=0; t<wfSteps; ++t)
						NextTimestep();
					done += wfSteps;
					continue;
				}
			}
		}
		// a block of k timesteps (temporal blocking), or one flat timestep
		unsigned int k = 0;
		if (m_Block>=0)
		{
			const std::vector<Engine_BlockedPlan>& plans = m_BlockCandidates[m_Block];
			k = BlockLength(iterTS-done, plans.front().k);
			if (k>=2)
				RunBlock(plans[plans.front().k - k]);
		}
		if (k<2)
		{
			k = 1;
			// an extension that needs the whole domain between the main updates (the steady-state
			// check reads the energy of all fields) gets the two main updates
			bool fused = m_Fused && !m_FlatSplit;
			for (size_t n=0; n<m_GPU_exts.size() && fused; ++n)
				fused = !m_GPU_exts[n]->NeedsFlatStep(numTS);
			if (fused)
				FusedStep();
			else
			{
				VoltageHalfStep();
				CurrentHalfStep();
			}
			NextTimestep();
		}
		done += k;
		TrialProgress(k);
	}
	TrialClock(false);
	FinishBatch();
	return true;
}

// A sub-grid follows in every half step, then the coupling of the two (the order
// of Engine_ThreadPool: the innermost coupling first).

void Engine_GPU::VoltageHalfStep()
{
	DeviceHalfStep(false, Domain(), numTS, [this]() {m_Backend->UpdateVoltages(Domain());});

	if (m_SubGrid)
	{
		static_cast<Engine_GPU*>(m_SubGrid)->VoltageHalfStep();
		SyncSubGridVoltages();
	}
}

void Engine_GPU::CurrentHalfStep()
{
	DeviceHalfStep(true, Domain(), numTS, [this]() {m_Backend->UpdateCurrents(Domain());});

	if (m_SubGrid)
	{
		static_cast<Engine_GPU*>(m_SubGrid)->CurrentHalfStep();
		SyncSubGridCurrents();
	}
}

bool Engine_GPU::CalcFastEnergy(const unsigned int numNodes[3], double& E_energy, double& H_energy) const
{
	if (!m_EnergyValid || !std::equal(numNodes, numNodes+3, m_EnergyNodes))
	{
		if (!m_Backend->CalcFastEnergy(numNodes, m_Energy[0], m_Energy[1]))
			return false;
		std::copy(numNodes, numNodes+3, m_EnergyNodes);
		m_EnergyValid = true;
		if (m_SharedMemory)
		{
			// CalcFastEnergy waits for the work stream, so shared host buffers are up to date too
			m_StaleVolt.stale = false;
			m_StaleCurr.stale = false;
		}
	}
	E_energy = m_Energy[0];
	H_energy = m_Energy[1];
	return true;
}

void Engine_GPU::NextTimestep()
{
	++numTS;
	if (m_SubGrid)
		static_cast<Engine_GPU*>(m_SubGrid)->NextTimestep();
}

void Engine_GPU::FinishBatch()
{
	// the sub-grid first fills itself from its own sub-grids (see Engine_ThreadPool::IterateTS())
	if (m_SubGrid)
	{
		static_cast<Engine_GPU*>(m_SubGrid)->FinishBatch();
		InterpolateFromSubGrid();
	}
	if (m_SharedMemory)
	{
		// Both fields have pending device writes, including the interpolation
		// above. A parent grid must publish the interpolated fields together.
		// Single grids can defer the wait until the first host read.
		m_StaleVolt.stale = true;
		m_StaleCurr.stale = true;
		if (m_SubGrid)
			UpdateHostMirror();
	}
	else
	{
		// read on demand, see GetVolt()
		MarkStale(m_StaleVolt);
		MarkStale(m_StaleCurr);
		// IterateTS() returns with its timesteps done, as on the CPU, e.g. for the
		// speed of the run: the kernels run asynchronously
		if (!m_History)
			m_Backend->Synchronize();
		else if (m_EnergyNodes[0])
			// the end criteria reads the energy after most of these batches: with one wait for both
			m_EnergyValid = m_Backend->DownloadWithEnergy(m_HistoryHost.data(), m_History->Records(), m_HistoryHost.size()*sizeof(float),
			                                              m_EnergyNodes, m_Energy[0], m_Energy[1]);
		else
			m_Backend->DeviceDownload(m_HistoryHost.data(), m_History->Records(), m_HistoryHost.size()*sizeof(float));
	}
}
