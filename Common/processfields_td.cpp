/*
*	Copyright (C) 2010 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include "processfields_td.h"
#include "Common/operator_base.h"
#include "tools/vtk_file_writer.h"
#include "tools/hdf5_file_writer.h"
#include "async_dumps.h"
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>

using namespace std;

ProcessFieldsTD::ProcessFieldsTD(Engine_Interface_Base* eng_if) : ProcessFields(eng_if)
{
	pad_length = 8;
	m_AsyncFailed = false;
	m_AsyncUsed = false;
	m_Snapshots = false;
}

ProcessFieldsTD::~ProcessFieldsTD()
{
	if (m_AsyncUsed)
		AsyncDumps::Get().Wait(this, false);
}

void ProcessFieldsTD::FinishAsync()
{
	if (!m_AsyncUsed)
		return;
	AsyncDumps::Get().Wait(this);
	m_AsyncUsed = false;
	if (m_AsyncFailed)
	{
		SetEnable(false);
		cerr << "ProcessFieldsTD::Process: can't dump to file... disabled! " << endl;
		m_AsyncFailed = false;
	}
}

// on the background writer: calculate the field from the snapshot \a src (if \a field is NULL) and write it
bool ProcessFieldsTD::WriteField(unsigned int ts, float time, ArrayLib::ArrayNIJK<float>* field, const float* src)
{
	ArrayLib::ArrayNIJK<float> calc_field;
	if (!field)
	{
		if (!CalcField(calc_field, src))
			return false;
		field = &calc_field;
	}
	if (m_fileType==VTK_FILETYPE)
	{
		m_Vtk_Dump_File->SetTimestep(ts);
		m_Vtk_Dump_File->ClearAllFields();
		m_Vtk_Dump_File->AddVectorField(GetFieldNameByType(m_DumpType), *field);
		return m_Vtk_Dump_File->Write();
	}
	stringstream ss;
	ss << std::setw( pad_length ) << std::setfill( '0' ) << ts;
	bool success = m_HDF5_Dump_File->WriteVectorField<float>(ss.str(), *field, g_settings.GetLegacyHDF5Dumps());
	float time_attr[1] = {time};
	success &= m_HDF5_Dump_File->WriteAttribute("/FieldData/TD/"+ss.str(),"time",time_attr,1);
	return success;
}

void ProcessFieldsTD::InitProcess()
{
	if (Enabled==false) return;

	ProcessFields::InitProcess();

	// before the run: the engine takes the dumped nodes of every dump before the first
	// snapshot, so this cannot be decided at the first dump
	m_Snapshots = GetGather() && m_Eng_Interface->PrepareSnapshotGather(m_Gather);

	if (m_Vtk_Dump_File)
		m_Vtk_Dump_File->SetHeader(string("openEMS TD Field Dump -- Interpolation: ")+m_Eng_Interface->GetInterpolationTypeString());

	if (m_HDF5_Dump_File)
	{
		m_HDF5_Dump_File->SetCurrentGroup("/FieldData/TD");
		// a dataset every few timesteps: keep the file open, see PostProcess()
		m_HDF5_Dump_File->SetKeepOpen(true);
	}
}

void ProcessFieldsTD::PostProcess()
{
	FinishAsync();
	ProcessFields::PostProcess();
	if (m_HDF5_Dump_File)
		m_HDF5_Dump_File->Close();
}

int ProcessFieldsTD::Process()
{
	if (Enabled==false) return -1;
	if (m_AsyncFailed)
	{
		FinishAsync();   // reports and disables
		return -1;
	}
	if (CheckTimestep()==false) return GetNextInterval();

	if ((m_fileType!=HDF5_FILETYPE) && (m_fileType!=VTK_FILETYPE))
	{
		SetEnable(false);
		cerr << "ProcessFieldsTD::Process: unknown File-Type" << endl;
		return -1;
	}

	// Both writers consume a snapshot or a private field while the engine continues.
	const unsigned int ts = m_Eng_Interface->GetNumberOfTimesteps();
	const float time = (float)m_Eng_Interface->GetTime(m_dualTime);
	const float *volt = NULL, *curr = NULL;
	const float* src = NULL;
	if (m_Snapshots && AsyncDumps::Get().Snapshot(m_Eng_Interface, ts, volt, curr))
		src = (m_DumpType==H_FIELD_DUMP) ? curr : volt;
	std::shared_ptr<ArrayLib::ArrayNIJK<float>> field;
	if (!src)
	{
		field = std::make_shared<ArrayLib::ArrayNIJK<float>>();
		if (!CalcField(*field))
		{
			SetEnable(false);
			cerr << "ProcessFieldsTD::Process: can't dump to file... disabled! " << endl;
			return GetNextInterval();
		}
	}
	m_AsyncUsed = true;
	AsyncDumps::Get().Push(this, src!=NULL, [this, ts, time, field, src]()
	{
		if (src)
			m_Eng_Interface->WaitFieldSnapshot();   // the copy may still run on the device
		if (!WriteField(ts, time, field.get(), src))
			m_AsyncFailed = true;
	});
	return GetNextInterval();
}
