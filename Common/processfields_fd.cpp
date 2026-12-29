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

#include "processfields_fd.h"
#include "Common/operator_base.h"
#include "tools/vtk_file_writer.h"
#include "tools/hdf5_file_writer.h"
#include "async_dumps.h"
#include "tools/useful.h"
#include "FDTD/engine_field_gather.h"
#include "FDTD/engine_gpu.h"
#include "FDTD/engine_interface_gpu_fdtd.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

using namespace std;

namespace
{
//! The values of W frequencies at one node: the operations of std::complex<double> with real factors, element by element
template <int W>
struct FreqPack
{
	double v[2*W];

	FreqPack& operator=(double val)
	{
		for (int i=0; i<W; ++i)
		{
			v[2*i] = val;
			v[2*i+1] = 0.0;
		}
		return *this;
	}
	FreqPack& operator+=(const FreqPack& o) {for (int i=0; i<2*W; ++i) v[i] += o.v[i]; return *this;}
	FreqPack& operator*=(double f) {for (int i=0; i<2*W; ++i) v[i] *= f; return *this;}
	FreqPack& operator/=(double f) {for (int i=0; i<2*W; ++i) v[i] /= f; return *this;}
	friend FreqPack operator+(FreqPack a, const FreqPack& b) {a += b; return a;}
	friend FreqPack operator*(FreqPack a, double f) {a *= f; return a;}
};

//! Field_Gather_FDTD::EvaluateSums() for several frequencies at once
/*!
  The same interpolation (Engine_Interface_FDTD::InterpolateField()) of the same raw sums, so the
  values are identical. But the positions and edge lengths of a node are looked up once for all
  frequencies of a pack, and the lines of the dump are split over threads.
  */
class FieldSums
{
public:
	FieldSums(const Engine_Interface_FDTD* eng_if, const Field_Gather_FDTD* gather, const unsigned int* numLines, unsigned int* const* posLines, double scale)
		: m_EngIf(eng_if), m_Op(eng_if->GetFDTDOperator()), m_Gather(gather), m_NumLines(numLines), m_PosLines(posLines), m_Scale(scale)
	{
		size_t start = 0;
		for (int n=0; n<3; ++n)
		{
			for (int d=0; d<3; ++d)
			{
				const std::vector<unsigned int>& lines = gather->region.lines[n][d];
				m_Pos[n][d].assign(m_Op->GetNumberOfLines(d, true), 0);
				for (size_t l=0; l<lines.size(); ++l)
					m_Pos[n][d].at(lines[l]) = l;
			}
			m_Start[n] = start;
			m_Stride[n][1] = gather->region.lines[n][2].size();
			m_Stride[n][0] = m_Stride[n][1]*gather->region.lines[n][1].size();
			start += gather->region.Size(n);
		}
	}

	template <int W>
	void Evaluate(size_t line_start, size_t line_stop, const std::vector<std::complex<float>>* sums, ArrayLib::ArrayNIJK<std::complex<float>>* const* fields) const
	{
		const std::complex<float>* src[W];
		std::complex<float>* dst[W];
		for (int w=0; w<W; ++w)
		{
			src[w] = sums[w].data();
			dst[w] = fields[w]->data();
		}
		const bool dual = m_Gather->HField();
		auto raw = [&](unsigned int n, const unsigned int* p) -> FreqPack<W>
		{
			FreqPack<W> value;
			const double delta = m_Op->GetEdgeLength(n, p, dual);
			if (delta==0)
			{
				value = 0.0;
				return value;
			}
			const size_t idx = m_Start[n] + m_Pos[n][0][p[0]]*m_Stride[n][0] + m_Pos[n][1][p[1]]*m_Stride[n][1] + m_Pos[n][2][p[2]];
			for (int w=0; w<W; ++w)
			{
				value.v[2*w] = src[w][idx].real()*m_Scale;
				value.v[2*w+1] = src[w][idx].imag()*m_Scale;
			}
			value /= delta;
			return value;
		};
		const size_t nj = m_NumLines[1], nk = m_NumLines[2];
		const size_t nodes = m_NumLines[0]*nj*nk;
		FreqPack<W> out[3];
		for (size_t l=line_start; l<line_stop; ++l)
			for (size_t k=0; k<nk; ++k)
			{
				const unsigned int pos[3] = {m_PosLines[0][l/nj], m_PosLines[1][l%nj], m_PosLines[2][k]};
				if (dual)
					m_EngIf->InterpolateDualField(pos, out, raw);
				else
					m_EngIf->InterpolateField(pos, out, raw);
				for (int n=0; n<3; ++n)
					for (int w=0; w<W; ++w)
						dst[w][n*nodes + l*nk + k] = std::complex<float>((float)out[n].v[2*w], (float)out[n].v[2*w+1]);
			}
	}

protected:
	const Engine_Interface_FDTD* m_EngIf;
	const Operator* m_Op;
	const Field_Gather_FDTD* m_Gather;
	const unsigned int* m_NumLines;
	unsigned int* const* m_PosLines;
	const double m_Scale;              //!< applied to the raw sums
	std::vector<size_t> m_Pos[3][3];   //!< [n][direction][line]: position of the line in the region
	size_t m_Start[3];
	size_t m_Stride[3][2];
};
}

ProcessFieldsFD::ProcessFieldsFD(Engine_Interface_Base* eng_if) : ProcessFields(eng_if)
{
	m_FieldDFT = -1;
	m_Snapshots = false;
	m_AsyncUsed = false;
	m_AsyncFailed = false;
}

ProcessFieldsFD::~ProcessFieldsFD()
{
	if (m_AsyncUsed)
		AsyncDumps::Get().Wait(this, false);
	for (size_t n = 0; n<m_FD_Fields.size(); ++n)
	{
		delete m_FD_Fields.at(n);
	}
	m_FD_Fields.clear();
}

void ProcessFieldsFD::InitProcess()
{
	m_FieldDFT = -1;
	m_Snapshots = false;
	if (Enabled==false) return;

	if (m_FD_Samples.size()==0)
	{
		cerr << "ProcessFieldsFD::InitProcess: No frequencies found... skipping this dump!" << endl;
		Enabled=false;
		return;
	}

	//setup the hdf5 file
	ProcessFields::InitProcess();

	if (m_Vtk_Dump_File)
		m_Vtk_Dump_File->SetHeader(string("openEMS FD Field Dump -- Interpolation: ")+m_Eng_Interface->GetInterpolationTypeString());

	if (m_HDF5_Dump_File)
	{
		m_HDF5_Dump_File->SetCurrentGroup("/FieldData/FD");
		m_HDF5_Dump_File->WriteAttribute("/FieldData/FD","frequency",m_FD_Samples);
	}

	//create data structures...
	for (size_t n = 0; n<m_FD_Samples.size(); ++n)
	{
		ArrayLib::ArrayNIJK<std::complex<float>>* field_fd = new ArrayLib::ArrayNIJK<std::complex<float>>("FD field", numLines);
		m_FD_Fields.push_back(field_fd);
	}

	// let the engine keep the sums (e.g. on the device), else sum them from field snapshots
	// in the background. Both need the node gather, so not the SAR dumps, whose dump type
	// has none, and both are decided before the run: the engine takes the dumped nodes of
	// every dump before the first snapshot
	if (GetGather())
	{
		m_FieldDFT = m_Eng_Interface->CreateFieldDFT(m_Gather, m_FD_Samples.size());
		if (m_FieldDFT<0)
			m_Snapshots = m_Eng_Interface->PrepareSnapshotGather(m_Gather);
	}
}

int ProcessFieldsFD::Process()
{
	if (Enabled==false) return -1;
	if (CheckTimestep()==false) return GetNextInterval();

	if ((m_FD_Interval==0) || (m_Eng_Interface->GetNumberOfTimesteps()%m_FD_Interval!=0))
		return GetNextInterval();

	std::vector<std::complex<float>> weights(m_FD_Samples.size());
	double T = m_Eng_Interface->GetTime(m_dualTime);
	for (size_t n = 0; n<m_FD_Samples.size(); ++n)
	{
		std::complex<float> exp_jwt_2_dt = std::exp( (std::complex<float>)(-2.0 * I_UNIT * PI * m_FD_Samples.at(n) * T) );
		exp_jwt_2_dt *= 2; // *2 for single-sided spectrum
		exp_jwt_2_dt *= Op->GetTimestep() * m_FD_Interval; // multiply with timestep-interval
		weights[n] = exp_jwt_2_dt;
	}
	++m_FD_SampleCount;

	// summed by the engine with the same weights: the fields never leave the device
	if (m_FieldDFT>=0)
	{
		// scaled to about one: the products with the timestep would be flushed to zero by the device
		const float scale = 1.0/GetFieldDFTScale();
		for (std::complex<float>& weight : weights)
			weight *= scale;
		m_Eng_Interface->AccumulateFieldDFT(m_FieldDFT, weights);
		return GetNextInterval();
	}

	// from a snapshot of the fields in the background, while the engine continues; the
	// single background thread adds the samples in order, so the sums are the same
	const float *volt = NULL, *curr = NULL;
	if (m_Snapshots && AsyncDumps::Get().Snapshot(m_Eng_Interface, m_Eng_Interface->GetNumberOfTimesteps(), volt, curr))
	{
		const float* src = (m_DumpType==H_FIELD_DUMP) ? curr : volt;
		m_AsyncUsed = true;
		AsyncDumps::Get().Push(this, true, [this, src, weights]()
		{
			m_Eng_Interface->WaitFieldSnapshot();   // the copy may still run on the device
			ArrayLib::ArrayNIJK<FDTD_FLOAT> field;
			if (CalcField(field, src))
				AddSample(field, weights);
			else
				m_AsyncFailed = true;
		});
		return GetNextInterval();
	}

	ArrayLib::ArrayNIJK<FDTD_FLOAT> tmp_field_td;
	if (!CalcField(tmp_field_td))
		return -1;
	AddSample(tmp_field_td, weights);
	return GetNextInterval();
}

void ProcessFieldsFD::AddSample(const ArrayLib::ArrayNIJK<FDTD_FLOAT>& field, const std::vector<std::complex<float>>& weights)
{
	// blocks of the field that stay in the cache for all frequencies, split over threads
	const FDTD_FLOAT* field_td = field.data();
	const size_t N = field.size(), block = 4096;
	const size_t blocks = (N+block-1)/block;
	const size_t num_threads = std::max<size_t>(1, std::min<size_t>(std::min<size_t>(AvailableThreads(), N*weights.size()/32768), blocks));
	RunDumpThreads(num_threads, [&](size_t t)
	{
		for (size_t b=blocks*t/num_threads; b<blocks*(t+1)/num_threads; ++b)
			for (size_t n=0; n<weights.size(); ++n)
			{
				std::complex<float>* field_fd = m_FD_Fields[n]->data();
				const std::complex<float> weight = weights[n];
				const size_t stop = std::min(N, (b+1)*block);
				for (size_t ijk=b*block; ijk<stop; ++ijk)
					field_fd[ijk] += field_td[ijk] * weight;
			}
	});
}

double ProcessFieldsFD::GetFieldDFTScale() const
{
	// a power of two, so scaling the sums changes no digit of them
	const double weight = 2.0*Op->GetTimestep()*m_FD_Interval;
	if (!(weight>0) || !std::isfinite(weight))
		return 1.0;
	return std::ldexp(1.0, std::max(-120, std::min(120, std::ilogb(weight))));
}

bool ProcessFieldsFD::ReadFieldDFT()
{
	const double scale = GetFieldDFTScale();
	const Engine_Interface_GPU_FDTD* eng_if = dynamic_cast<const Engine_Interface_GPU_FDTD*>(m_Eng_Interface);
	const Field_Gather_FDTD* gather = dynamic_cast<const Field_Gather_FDTD*>(m_Gather);
	Engine_GPU* eng = eng_if ? dynamic_cast<Engine_GPU*>(eng_if->GetFDTDOperator()->GetEngine()) : NULL;
	if (!eng || !gather || (eng!=eng_if->GetFDTDEngine()))
	{
		if (!m_Eng_Interface->ReadFieldDFT(m_FieldDFT, m_FD_Fields))
			return false;
		for (ArrayLib::ArrayNIJK<std::complex<float>>* field : m_FD_Fields)
			for (size_t ijk=0; ijk<field->size(); ++ijk)
				field->data()[ijk] *= (float)scale;
		return true;
	}

	const size_t values = gather->region.Size();
	const size_t lines = (size_t)numLines[0]*numLines[1];
	const size_t num_threads = std::max<size_t>(1, std::min<size_t>(std::min<size_t>(AvailableThreads(), lines*numLines[2]/1024), lines));
	const FieldSums eval(eng_if, gather, numLines, posLines, scale);
	// up to eight frequencies at once, fewer for large dumps: at most 64 MiB of sums, or one frequency
	size_t width = 8;
	while ((width>1) && (width*values*sizeof(std::complex<float>) > ((size_t)64<<20)))
		width /= 2;
	std::vector<std::complex<float>> sums[8];
	for (size_t f=0; f<m_FD_Fields.size(); f+=width)
	{
		while (width>m_FD_Fields.size()-f)
			width /= 2;
		// from the engine on this thread only
		for (size_t w=0; w<width; ++w)
			if (!eng->ReadFieldDFT(m_FieldDFT, f+w, sums[w]) || (sums[w].size()!=values))
				return false;
		RunDumpThreads(num_threads, [&](size_t t)
		{
			const size_t start = lines*t/num_threads, stop = lines*(t+1)/num_threads;
			switch (width)
			{
			case 8: eval.Evaluate<8>(start, stop, sums, &m_FD_Fields[f]); break;
			case 4: eval.Evaluate<4>(start, stop, sums, &m_FD_Fields[f]); break;
			case 2: eval.Evaluate<2>(start, stop, sums, &m_FD_Fields[f]); break;
			default: eval.Evaluate<1>(start, stop, sums, &m_FD_Fields[f]); break;
			}
		});
	}
	return true;
}

void ProcessFieldsFD::FinishAsync()
{
	if (!m_AsyncUsed)
		return;
	AsyncDumps::Get().Wait(this);
	m_AsyncUsed = false;
	if (m_AsyncFailed)
	{
		cerr << "ProcessFieldsFD: can't calculate the field of a sample... the frequency domain dump is incomplete!" << endl;
		m_AsyncFailed = false;
	}
}

void ProcessFieldsFD::PostProcess()
{
	if (Enabled==false) return;
	FinishAsync();
	if ((m_FieldDFT>=0) && !ReadFieldDFT())
		cerr << "ProcessFieldsFD::PostProcess: can't read the frequency domain fields of the engine!" << endl;
	DumpFDData();
}

void ProcessFieldsFD::DumpFDData()
{
	if (m_fileType==VTK_FILETYPE)
	{
		ArrayLib::ArrayNIJK<float> tmp_field("field", numLines);
		std::complex<float>* field_fd = NULL;
		float* field = tmp_field.data();
		double angle=0;
		int Nr_Ph = 21;
		const size_t size = tmp_field.size();
		const size_t num_threads = std::max<size_t>(1, std::min<size_t>(AvailableThreads(), size/16384));
		// field[ijk] = fn(ijk) for all values
		auto calc = [&](auto fn)
		{
			RunDumpThreads(num_threads, [&](size_t t)
			{
				for (size_t ijk=size*t/num_threads; ijk<size*(t+1)/num_threads; ++ijk)
					field[ijk] = fn(ijk);
			});
		};

		for (size_t n = 0; n<m_FD_Samples.size(); ++n)
		{
			std::string str_freq;
			double freq = m_FD_Samples.at(n);
			if ((freq-long(freq))==0)
				// if the frequency is a natural number, export as long
				str_freq = std::to_string(long(freq));
			else
				str_freq = std::to_string(freq);

			field_fd = m_FD_Fields.at(n)->data();
			//dump multiple phase to vtk-files
			for (int p=0; p<Nr_Ph; ++p)
			{
				angle = 2.0 * PI * p / Nr_Ph;
				std::complex<float> exp_jwt = std::exp( (std::complex<float>)(I_UNIT * angle) );
				calc([&](size_t ijk) {return real(field_fd[ijk] * exp_jwt);});

				stringstream ss;
				ss << m_filename << fixed << "_f=" << str_freq << "_p=" << std::setw( 3 ) << std::setfill( '0' ) <<(int)(angle * 180 / PI);

				m_Vtk_Dump_File->SetFilename(ss.str());
				m_Vtk_Dump_File->ClearAllFields();
				m_Vtk_Dump_File->AddVectorField(GetFieldNameByType(m_DumpType),tmp_field);
				if (m_Vtk_Dump_File->Write()==false)
					cerr << "ProcessFieldsFD::Process: can't dump to file... abort! " << endl;
			}

			{
				//dump magnitude to vtk-files
				calc([&](size_t ijk) {return abs(field_fd[ijk]);});

				stringstream ss;
				ss << m_filename << fixed << "_f=" << str_freq << "_abs";
				m_Vtk_Dump_File->SetFilename(ss.str());
				m_Vtk_Dump_File->ClearAllFields();
				m_Vtk_Dump_File->AddVectorField(GetFieldNameByType(m_DumpType),tmp_field);
				if (m_Vtk_Dump_File->Write()==false)
					cerr << "ProcessFieldsFD::Process: can't dump to file... abort! " << endl;
			}

			{
				//dump phase to vtk-files
				calc([&](size_t ijk) {return arg(field_fd[ijk]);});

				stringstream ss;
				ss << m_filename << fixed << "_f=" << str_freq << "_arg";
				m_Vtk_Dump_File->SetFilename(ss.str());
				m_Vtk_Dump_File->ClearAllFields();
				m_Vtk_Dump_File->AddVectorField(GetFieldNameByType(m_DumpType),tmp_field);
				if (m_Vtk_Dump_File->Write()==false)
					cerr << "ProcessFieldsFD::Process: can't dump to file... abort! " << endl;
			}
		}
		return;
	}

	if (m_fileType==HDF5_FILETYPE)
	{
		// open the file once for all frequencies, not twice for each
		m_HDF5_Dump_File->SetKeepOpen(true);
		for (size_t n = 0; n<m_FD_Samples.size(); ++n)
		{
			stringstream ss;
			ss << "f" << n;
			// size_t datasize[]={numLines[0],numLines[1],numLines[2]};
			if (m_HDF5_Dump_File->WriteVectorField<std::complex<float>>(ss.str(), *m_FD_Fields.at(n), g_settings.GetLegacyHDF5Dumps())==false)
				cerr << "ProcessFieldsFD::Process: can't dump to file...! " << endl;

			if (g_settings.GetLegacyHDF5Dumps())
			{
				if (m_HDF5_Dump_File->WriteAttribute("/FieldData/FD/"+ss.str()+"_real", "frequency", m_FD_Samples.at(n))==false)
					cerr << "ProcessFieldsFD::Process: can't dump to file...! " << endl;
				if (m_HDF5_Dump_File->WriteAttribute("/FieldData/FD/"+ss.str()+"_imag", "frequency", m_FD_Samples.at(n))==false)
					cerr << "ProcessFieldsFD::Process: can't dump to file...! " << endl;
			}
			else if (m_HDF5_Dump_File->WriteAttribute("/FieldData/FD/"+ss.str(), "frequency", m_FD_Samples.at(n))==false)
				cerr << "ProcessFieldsFD::Process: can't dump to file...! " << endl;
		}
		m_HDF5_Dump_File->SetKeepOpen(false);
		return;
	}

	cerr << "ProcessFieldsFD::Process: unknown File-Type" << endl;
}
