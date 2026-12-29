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
  Tests for two parts of the GPU engine that need no device:
  Engine_GPU::CacheTile(), the tile of a grid larger than the cache for replayed
  blocks: whatever it chooses is at least two timesteps deep, wide enough for
  its depth, and stays in the cache on all of its way.
  GPU_BackendLoader, the backend created in the background: handed over once, or
  deleted if nobody took it.

  Run through ctest. Exits non-zero and prints "FAIL: ..." per failed check.
*/

#include "FDTD/engine_gpu.h"
#include "FDTD/gpu_backend.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

static int g_failures = 0;

static void Expect(bool good, const std::string& what)
{
	if (good)
		return;
	std::cerr << "FAIL: " << what << std::endl;
	++g_failures;
}

static void CheckTiles()
{
	const double nodeBytes = 70, MiB = 1048576;
	int found = 0;
	for (unsigned int nx : {20u, 100u, 288u, 1000u})
		for (unsigned int ny : {20u, 224u, 700u})
			for (unsigned int nz : {30u, 56u, 300u})
				for (double cache : {4*MiB, 48*MiB, 128*MiB})
					for (unsigned int batch : {0u, 1u, 2u, 7u, 43u, 74u})
						for (bool cutY : {false, true})
						{
							const unsigned int lines[3] = {nx, ny, nz};
							const double line = nz*nodeBytes;
							Engine_GPU::CacheTileSize t;
							if (!Engine_GPU::CacheTile(lines, line, cache, cutY, batch, t))
								continue;
							++found;
							const std::string what = "tile k" + std::to_string(t.k) + " " + std::to_string(t.wS) + "x" + std::to_string(t.wM) + " of "
							                       + std::to_string(nx) + "x" + std::to_string(ny) + "x" + std::to_string(nz) + ", batch " + std::to_string(batch);
							Expect((t.k>=2) && (t.wS<=nx) && (t.wM<=ny) && ((t.wS<nx) || (t.wM<ny)), what + ": size");
							Expect(cutY || (t.wM==ny), what + ": y must not be cut");
							Expect((t.wS==nx) || (2*t.k<t.wS), what + ": too deep along x");
							Expect((t.wM==ny) || (2*t.k<t.wM), what + ": too deep along y");
							const double x = (t.wS==nx) ? nx : t.wS + t.k, y = (t.wM==ny) ? ny : t.wM + t.k;
							Expect(x*y*line<=cache, what + ": leaves the cache");
							Expect((batch<2) || (t.k<=batch), what + ": deeper than the batch");
						}
	Expect(found>0, "no tile at all");

	// four times the cache: a tile; a cross-section no two planes of which fit, without cutting y: none
	const unsigned int board[3] = {288, 224, 56}, thick[3] = {100, 2000, 2000};
	Engine_GPU::CacheTileSize t;
	Expect(Engine_GPU::CacheTile(board, 56*nodeBytes, 48*MiB, true, 74, t), "no tile for a board");
	Expect(!Engine_GPU::CacheTile(thick, 2000*nodeBytes, 48*MiB, false, 74, t), "a tile of planes larger than the cache");
}

static void CheckLoader()
{
	{
		GPU_BackendLoader loader("reference");
		std::unique_ptr<GPU_Backend> backend(loader.Take());
		Expect(backend!=NULL, "no reference backend");
	}
	GPU_BackendLoader unused("reference");   // nobody takes it, e.g. after a failed setup
}

int main()
{
	try
	{
		CheckTiles();
		CheckLoader();
	}
	catch (const std::exception& e)
	{
		Expect(false, e.what());
	}
	if (g_failures==0)
		std::cout << "test_gpu_engine: all checks passed" << std::endl;
	return g_failures ? 1 : 0;
}
