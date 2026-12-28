/*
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

#include "Common/async_dumps.h"
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>

// The detached worker must hand a failed snapshot back to its own caller,
// whether the caller queues another sample or waits for the last one.
int main()
{
	AsyncDumps& dumps = AsyncDumps::Get();
	int a = 0, b = 0;
	for (bool last : {false, true})
	{
		dumps.Push(&a, true, [] {throw std::runtime_error("snapshot");});
		dumps.Push(&b, true, [&] {++b;});
		dumps.Wait(&b);
		try
		{
			if (last)
				dumps.Wait(&a);
			else
				dumps.Push(&a, true, [&] {++a;});
			std::cerr << "missing snapshot error" << std::endl;
			return 1;
		}
		catch (const std::runtime_error& e)
		{
			if (std::string(e.what())!="snapshot")
				throw;
		}
		dumps.Wait(&a);
	}
	// An owner being destroyed during unwinding must only drain the task.
	dumps.Push(&a, true, [] {throw std::bad_alloc();});
	dumps.Wait(&a, false);
	dumps.Push(&a, false, [&] {++a;});
	dumps.Wait(&a);
	return (a==1 && b==2) ? 0 : 1;
}
