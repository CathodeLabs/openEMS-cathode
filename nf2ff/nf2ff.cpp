/*
*	Copyright (C) 2012-2014 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#define _USE_MATH_DEFINES
#include "nf2ff.h"
#include "nf2ff_calc.h"
#include "../tools/array_ops.h"
#include "../tools/arraylib/array_ij.h"
#include "../tools/useful.h"
#include "../tools/hdf5_file_reader.h"
#include "../tools/hdf5_file_writer.h"
#include <hdf5.h>
#include <boost/algorithm/string.hpp>
#include <clocale>
#include <limits>
#include <vector>
#include <cmath>
#include <complex>
#include <iostream>
#include <sstream>

//external libs
#include "tinyxml.h"

using namespace std;

namespace
{

struct H5FileGuard
{
	hid_t id = -1;
	explicit H5FileGuard(const string& fn) { id = H5Fopen(fn.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT); }
	~H5FileGuard() { if (id >= 0) H5Fclose(id); }
	H5FileGuard(const H5FileGuard&) = delete;
	H5FileGuard& operator=(const H5FileGuard&) = delete;
};

// H5Aread transfers the entire attribute, even when the destination is a scalar.
static bool ReadSingleValue(hid_t attr, hid_t type, void* value)
{
	hid_t space = H5Aget_space(attr);
	if (space < 0)
		return false;
	const bool single = H5Sget_simple_extent_npoints(space) == 1;
	H5Sclose(space);
	return single && H5Aread(attr, type, value) >= 0;
}

// Check extents before converting to ArrayNIJK indices or allocating storage.
static bool VectorShapeFits(const hsize_t* dims)
{
	size_t remaining = std::numeric_limits<size_t>::max() / (3 * sizeof(std::complex<float>));
	for (int n=1; n<4; ++n)
	{
		if (dims[n]==0 || dims[n]>std::numeric_limits<unsigned int>::max() || dims[n]>remaining)
			return false;
		remaining /= dims[n];
	}
	return dims[0]==3;
}

static bool IsNonLegacyH5(hid_t file)
{
	if (file < 0)
		return false;
	if (H5Aexists_by_name(file, "/", "openEMS_HDF5_version", H5P_DEFAULT) <= 0)
		return true; // file_ver == 0 -> HDF5_File_Reader sets m_legacy_fmt = false
	hid_t attr = H5Aopen_by_name(file, "/", "openEMS_HDF5_version", H5P_DEFAULT, H5P_DEFAULT);
	if (attr < 0)
		return false;
	hid_t type = H5Aget_type(attr);
	double ver = 0.0;
	bool ok = (type >= 0 && H5Tequal(type, H5T_NATIVE_DOUBLE) > 0 && ReadSingleValue(attr, type, &ver));
	if (type >= 0) H5Tclose(type);
	H5Aclose(attr);
	if (!ok)
		return false;
	if (ver <= 0.2)
		return (ver <= 0.0);
	if (H5Aexists_by_name(file, "/", "legacy_fmt", H5P_DEFAULT) <= 0)
		return true;
	hid_t lattr = H5Aopen_by_name(file, "/", "legacy_fmt", H5P_DEFAULT, H5P_DEFAULT);
	if (lattr < 0)
		return false;
	hid_t ltype = H5Aget_type(lattr);
	hbool_t legacy = true;
	ok = (ltype >= 0 && H5Tequal(ltype, H5T_NATIVE_HBOOL) > 0 && ReadSingleValue(lattr, ltype, &legacy));
	if (ltype >= 0) H5Tclose(ltype);
	H5Aclose(lattr);
	return ok && !legacy;
}

static bool ReadFDVectorFast(hid_t file, size_t idx, ArrayLib::ArrayNIJK<std::complex<float>>& data)
{
	string ds_name = "/FieldData/FD/f" + to_string(idx);
	hid_t dset = H5Dopen(file, ds_name.c_str(), H5P_DEFAULT);
	if (dset < 0)
		return false;
	hid_t type = H5Dget_type(dset);
	hid_t space = H5Dget_space(dset);
	if (type < 0 || space < 0)
	{
		if (space >= 0) H5Sclose(space);
		if (type >= 0) H5Tclose(type);
		H5Dclose(dset);
		return false;
	}
	bool typeOk = (H5Tget_class(type) == H5T_COMPOUND) && (H5Tget_size(type) == 2 * sizeof(float));
	int ndims = H5Sget_simple_extent_ndims(space);
	hsize_t dims[4] = {0, 0, 0, 0};
	bool ok = false;
	if (typeOk && ndims == 4 && H5Sget_simple_extent_dims(space, dims, NULL) == 4 && VectorShapeFits(dims))
	{
		unsigned int ui_dim[3] = {(unsigned int)dims[1], (unsigned int)dims[2], (unsigned int)dims[3]};
		data.Init(ds_name, ui_dim);
		ok = (H5Dread(dset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, (void*)data.data()) >= 0);
	}
	H5Sclose(space);
	H5Tclose(type);
	H5Dclose(dset);
	return ok;
}

static herr_t CollectTDLinkName(hid_t group, const char* name,
#if H5_VERSION_GE(1,12,0)
                                const H5L_info2_t* info,
#else
                                const H5L_info_t* info,
#endif
                                void* op_data)
{
	(void)group;
	(void)info;
	static_cast<vector<string>*>(op_data)->push_back(name);
	return 0;
}

// Fast non-legacy TD-to-FD DFT: single open file handle, reusable read buffer, zero repeated H5Fis_hdf5
static bool CalcFDVectorDataFast(const string& filename,
                                 const vector<float>& frequencies,
                                 vector<ArrayLib::ArrayNIJK<std::complex<float>>*>& FD_data)
{
	H5FileGuard fg(filename);
	if (fg.id < 0 || !IsNonLegacyH5(fg.id))
		return false;
	if (H5Lexists(fg.id, "/FieldData/TD", H5P_DEFAULT) <= 0)
		return false;
	hid_t td_grp = H5Gopen(fg.id, "/FieldData/TD", H5P_DEFAULT);
	if (td_grp < 0)
		return false;

	vector<string> ts_names;
	hsize_t lit_idx = 0;
#if H5_VERSION_GE(1,12,0)
	bool lit_ok = (H5Literate2(td_grp, H5_INDEX_NAME, H5_ITER_INC, &lit_idx, CollectTDLinkName, &ts_names) >= 0);
#else
	bool lit_ok = (H5Literate(td_grp, H5_INDEX_NAME, H5_ITER_INC, &lit_idx, CollectTDLinkName, &ts_names) >= 0);
#endif
	if (!lit_ok || ts_names.empty())
	{
		H5Gclose(td_grp);
		return false;
	}

	auto readStep = [&](const string& name, float& tval, vector<float>& buf, unsigned int ui_dim[3], bool first) -> bool {
		hid_t dset = H5Dopen(td_grp, name.c_str(), H5P_DEFAULT);
		if (dset < 0)
			return false;
		bool ok = false;
		if (H5Aexists(dset, "time") > 0)
		{
			hid_t attr = H5Aopen(dset, "time", H5P_DEFAULT);
			if (attr >= 0)
			{
				hid_t atype = H5Aget_type(attr);
				ok = (atype >= 0 && H5Tequal(atype, H5T_NATIVE_FLOAT) > 0 && ReadSingleValue(attr, atype, &tval));
				if (atype >= 0) H5Tclose(atype);
				H5Aclose(attr);
			}
		}
		if (ok)
		{
			hid_t type = H5Dget_type(dset);
			hid_t space = H5Dget_space(dset);
			hsize_t dims[4] = {0, 0, 0, 0};
			ok = (type >= 0 && space >= 0 && H5Tequal(type, H5T_NATIVE_FLOAT) > 0 &&
			      H5Sget_simple_extent_ndims(space) == 4 &&
			      H5Sget_simple_extent_dims(space, dims, NULL) == 4 && VectorShapeFits(dims));
			if (ok)
			{
				if (first)
				{
					ui_dim[0] = (unsigned int)dims[1];
					ui_dim[1] = (unsigned int)dims[2];
					ui_dim[2] = (unsigned int)dims[3];
					buf.resize((size_t)3 * ui_dim[0] * ui_dim[1] * ui_dim[2]);
				}
				else
				{
					ok = (dims[1] == ui_dim[0] && dims[2] == ui_dim[1] && dims[3] == ui_dim[2]);
				}
				if (ok)
					ok = (H5Dread(dset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()) >= 0);
			}
			if (space >= 0) H5Sclose(space);
			if (type >= 0) H5Tclose(type);
		}
		H5Dclose(dset);
		return ok;
	};

	unsigned int datasize[3] = {0, 0, 0};
	vector<float> td_buf;
	float time = 0.0f;
	if (!readStep(ts_names[0], time, td_buf, datasize, true))
	{
		H5Gclose(td_grp);
		return false;
	}

	const size_t nFreq = frequencies.size();
	const size_t N = td_buf.size();
	FD_data.resize(nFreq, NULL);
	for (size_t fn = 0; fn < nFreq; ++fn)
		FD_data[fn] = new ArrayLib::ArrayNIJK<std::complex<float>>("FD", datasize);

	const complex<float> PI_2_I(0.0f, (float)(-2.0 * M_PI));
	float time_diff = 0.0f;
	float time_old = 0.0f;

	for (size_t ts = 0; ts < ts_names.size(); ++ts)
	{
		if (ts > 0 && !readStep(ts_names[ts], time, td_buf, datasize, false))
		{
			for (size_t fn = 0; fn < nFreq; ++fn)
				delete FD_data[fn];
			FD_data.clear();
			H5Gclose(td_grp);
			return false;
		}
		if ((ts > 1) && fabs(time_diff - (time - time_old)) > 1e15f)
		{
			for (size_t fn = 0; fn < nFreq; ++fn)
				delete FD_data[fn];
			FD_data.clear();
			H5Gclose(td_grp);
			return false;
		}
		time_diff = time - time_old;
		const float* td_ptr = td_buf.data();
		for (size_t fn = 0; fn < nFreq; ++fn)
		{
			const complex<float> w = exp(PI_2_I * frequencies[fn] * time);
			const float wr = w.real(), wi = w.imag();
			float* fd_ptr = reinterpret_cast<float*>(FD_data[fn]->data());
			for (size_t n = 0; n < N; ++n)
			{
				const float v = td_ptr[n];
				fd_ptr[2 * n + 0] += v * wr;
				fd_ptr[2 * n + 1] += v * wi;
			}
		}
		time_old = time;
	}

	H5Gclose(td_grp);

	time_diff *= 2.0f;
	for (size_t fn = 0; fn < nFreq; ++fn)
	{
		complex<float>* fd_ptr = FD_data[fn]->data();
		for (size_t n = 0; n < N; ++n)
			fd_ptr[n] *= time_diff;
	}
	return true;
}

} // anonymous namespace

nf2ff::nf2ff(vector<float> freq, vector<float> theta, vector<float> phi, vector<float> center, unsigned int numThreads)
{
	setlocale(LC_NUMERIC, "en_US.UTF-8");
	m_freq = freq;

	m_numTheta = theta.size();
	m_theta = new float[m_numTheta];
	for (size_t n=0;n<m_numTheta;++n)
		 m_theta[n]=theta.at(n);

	m_numPhi = phi.size();
	m_phi = new float[m_numPhi];
	for (size_t n=0;n<m_numPhi;++n)
		 m_phi[n]=phi.at(n);

	m_nf2ff.resize(freq.size(),NULL);
	for (size_t fn=0;fn<freq.size();++fn)
	{
		m_nf2ff.at(fn) = new nf2ff_calc(freq.at(fn),theta, phi, center);
		if (numThreads)
			m_nf2ff.at(fn)->SetNumThreads(numThreads);
	}
	m_radius = 1;
	m_Verbose = 0;
	m_legacy_fmt = false;
}

nf2ff::~nf2ff()
{
	m_freq.clear();
	for (size_t fn=0;fn<m_nf2ff.size();++fn)
		delete m_nf2ff.at(fn);
	m_nf2ff.clear();

	delete[] m_phi;
	m_phi = NULL;
	delete[] m_theta;
	m_theta = NULL;
}

void nf2ff::SetRadius(float radius)
{
	m_radius = radius;
	for (size_t fn=0;fn<m_nf2ff.size();++fn)
		m_nf2ff.at(fn)->SetRadius(radius);
}

void nf2ff::SetPermittivity(vector<float> permittivity)
{
	if (permittivity.size()==0)
		return;

	m_permittivity = permittivity;
	if (permittivity.size()==1)
	{
		for (size_t fn=0;fn<m_nf2ff.size();++fn)
			m_nf2ff.at(fn)->SetPermittivity(permittivity.at(0));
		return;
	}

	if (permittivity.size()!=m_freq.size())
	{
		cerr << __func__ << ": Error, permittivity vector size must match number of set frequencies! skipping!" << endl;
		return;
	}
	for (size_t fn=0;fn<m_nf2ff.size();++fn)
		m_nf2ff.at(fn)->SetPermittivity(permittivity.at(fn));
}

void nf2ff::SetPermeability(vector<float> permeability)
{
	if (permeability.size()==0)
		return;

	m_permeability = permeability;
	if (permeability.size()==1)
	{
		for (size_t fn=0;fn<m_nf2ff.size();++fn)
			m_nf2ff.at(fn)->SetPermeability(permeability.at(0));
		return;
	}

	if (permeability.size()!=m_freq.size())
	{
		cerr << __func__ << ": Error, permeability vector size must match number of set frequencies! skipping!" << endl;
		return;
	}
	for (size_t fn=0;fn<m_nf2ff.size();++fn)
		m_nf2ff.at(fn)->SetPermeability(permeability.at(fn));
}

void nf2ff::SetMirror(int type, int dir, float pos)
{
	if (m_Verbose>0)
		cerr << "Enable mirror of type: "<< type << " in direction: " << dir << " at: " << pos << endl;
	for (size_t fn=0;fn<m_nf2ff.size();++fn)
		m_nf2ff.at(fn)->SetMirror(type, dir, pos);
}


double nf2ff::GetTotalRadPower(size_t f_idx) const
{
	return m_nf2ff.at(f_idx)->GetTotalRadPower();
}

double nf2ff::GetMaxDirectivity(size_t f_idx) const
{
	return m_nf2ff.at(f_idx)->GetMaxDirectivity();
}

bool nf2ff::AnalyseXMLNode(TiXmlElement* ti_nf2ff)
{
	if (ti_nf2ff==NULL)
		return false;

	unsigned int numThreads=0;
	int ihelp=0;
	if (ti_nf2ff->QueryIntAttribute("NumThreads",&ihelp) == TIXML_SUCCESS)
	{
		numThreads = ihelp;
		cerr << "nf2ff: Set number of threads to: " << numThreads << endl;
	}
	int Verbose=0;
	if (ti_nf2ff->QueryIntAttribute("Verbose",&Verbose) == TIXML_SUCCESS)
		cerr << "nf2ff: Set verbose level to " << Verbose << endl;
	else
		Verbose = 0;

	const char* attr = NULL;
	attr = ti_nf2ff->Attribute("freq");
	if (attr==NULL)
	{
		cerr << "nf2ff::AnalyseXMLNode: Can't read frequency information..." << endl;
		return false;
	}
	vector<float> freq = SplitString2Float(attr);

	vector<float> center;
	attr = ti_nf2ff->Attribute("Center");
	if (attr!=NULL)
		center = SplitString2Float(attr);

	attr = ti_nf2ff->Attribute("Outfile");
	if (attr==NULL)
	{
		cerr << "nf2ff::AnalyseXMLNode: Can't read output file name..." << endl;
		return false;
	}
	string outfile = string(attr);
	if (outfile.empty())
	{
		cerr << "nf2ff::AnalyseXMLNode: outfile is empty, skipping nf2ff... " << endl;
		return false;
	}

	TiXmlElement* ti_theta = ti_nf2ff->FirstChildElement("theta");
	if (ti_theta==NULL)
	{
		cerr << "nf2ff::AnalyseXMLNode: Can't read theta values ... " << endl;
		return false;
	}
	TiXmlNode* ti_theta_node = ti_theta->FirstChild();
	if (ti_theta_node==NULL)
	{
		cerr << "nf2ff::AnalyseXMLNode: Can't read theta text child ... " << endl;
		return false;
	}
	TiXmlText* ti_theta_text = ti_theta_node->ToText();
	if (ti_theta_text==NULL)
	{
		cerr << "nf2ff::AnalyseXMLNode: Can't read theta text values ... " << endl;
		return false;
	}
	vector<float> theta = SplitString2Float(ti_theta_text->Value());

	TiXmlElement* ti_phi = ti_nf2ff->FirstChildElement("phi");
	if (ti_phi==NULL)
	{
		cerr << "nf2ff::AnalyseXMLNode: Can't read phi values ... " << endl;
		return false;
	}
	TiXmlNode* ti_phi_node = ti_phi->FirstChild();
	if (ti_phi_node==NULL)
	{
		cerr << "nf2ff::AnalyseXMLNode: Can't read phi text child ... " << endl;
		return false;
	}
	TiXmlText* ti_phi_text = ti_phi_node->ToText();
	if (ti_phi_text==NULL)
	{
		cerr << "nf2ff::AnalyseXMLNode: Can't read phi text values ... " << endl;
		return false;
	}
	vector<float> phi = SplitString2Float(ti_phi_text->Value());

	nf2ff* l_nf2ff = new nf2ff(freq,theta,phi,center,numThreads);
	l_nf2ff->SetVerboseLevel(Verbose);

	attr = ti_nf2ff->Attribute("Eps_r");
	if (attr!=NULL)
		l_nf2ff->SetPermittivity(SplitString2Float(attr));

	attr = ti_nf2ff->Attribute("Mue_r");
	if (attr!=NULL)
		l_nf2ff->SetPermeability(SplitString2Float(attr));

	float radius = 1;
	if (ti_nf2ff->QueryFloatAttribute("Radius",&radius) ==  TIXML_SUCCESS)
		l_nf2ff->SetRadius(radius);

	int legacy_fmt = 0;
	if (ti_nf2ff->QueryIntAttribute("LegacyHDF5",&legacy_fmt) == TIXML_SUCCESS)
		l_nf2ff->SetLegacyFormat(legacy_fmt!=0);

	// read mirrors
	TiXmlElement* ti_Mirror = ti_nf2ff->FirstChildElement("Mirror");
	int dir=-1;
	string type;
	float pos=0.0;
	while (ti_Mirror!=NULL)
	{
		type = string(ti_Mirror->Attribute("Type"));
		if (ti_Mirror->QueryIntAttribute("Dir",&dir) != TIXML_SUCCESS)
			dir = -1;
		if (ti_Mirror->QueryFloatAttribute("Pos",&pos) != TIXML_SUCCESS)
			dir = -1;
		if ((dir>=0) && (strcmp(type.c_str(),"PEC")==0))
			l_nf2ff->SetMirror(MIRROR_PEC, dir, pos);
		else if ((dir>=0) && (strcmp(type.c_str(),"PMC")==0))
			l_nf2ff->SetMirror(MIRROR_PMC, dir, pos);
		ti_Mirror = ti_Mirror->NextSiblingElement("Mirror");
	}

	TiXmlElement* ti_Planes = ti_nf2ff->FirstChildElement("Planes");
	string E_name;
	string H_name;
	while (ti_Planes!=NULL)
	{
		E_name = string(ti_Planes->Attribute("E_Field"));
		H_name = string(ti_Planes->Attribute("H_Field"));
		if ((!E_name.empty()) && (!H_name.empty()))
		{
			if (l_nf2ff->AnalyseFile(E_name,H_name)==false)
			{
				cerr << "nf2ff::AnalyseXMLNode: Error, analysing Plane ... " << endl;
				delete l_nf2ff;
				return false;
			}
		}
		else
		{
			cerr << "nf2ff::AnalyseXMLNode: Error, invalid plane entry ... " << endl;
			delete l_nf2ff;
			return false;
		}
		ti_Planes = ti_Planes->NextSiblingElement("Planes");
	}
	l_nf2ff->Write2HDF5(outfile);
	delete l_nf2ff;
	return true;
}

bool nf2ff::AnalyseXMLFile(string filename)
{
	TiXmlDocument doc(filename.c_str());
	if (!doc.LoadFile())
	{
		cerr << "nf2ff::AnalyseXMLFile: Error loading xml-file failed!!! File: " << filename << endl;
		return false;
	}
	TiXmlElement* ti_nf2ff = doc.FirstChildElement("nf2ff");
	if (ti_nf2ff==NULL)
	{
		cerr << "nf2ff::AnalyseXMLFile: Can't read nf2ff ... " << endl;
		return false;
	}

	return AnalyseXMLNode(ti_nf2ff);
}

bool nf2ff::AnalyseFile(string E_Field_file, string H_Field_file)
{
	HDF5_File_Reader E_file(E_Field_file);
	HDF5_File_Reader H_file(H_Field_file);

	if (m_Verbose>0)
		cerr << "nf2ff: Reading planes: " << E_Field_file << " & " << H_Field_file << endl;

	// read E-mesh
	float* E_lines[3]={NULL,NULL,NULL};
	unsigned int E_numLines[3];
	int E_meshType;
	if (E_file.ReadMesh(E_lines, E_numLines, E_meshType) == false)
	{
		cerr << "nf2ff::AnalyseFile: Error reading  E-field mesh..." << endl;
		return false;
	}

	// read H-mesh
	float* H_lines[3]={NULL,NULL,NULL};
	unsigned int H_numLines[3];
	int H_meshType;
	if (H_file.ReadMesh(H_lines, H_numLines, H_meshType) == false)
	{
		cerr << "nf2ff::AnalyseFile: Error reading H-Field mesh..." << endl;
		for (int n=0;n<3;++n)
			delete[] E_lines[n];
		return false;
	}

	// compare E/H meshs
	if (E_meshType!=H_meshType)
	{
		cerr << "nf2ff::AnalyseFile: Error mesh types don't agree" << endl;
		for (int n=0;n<3;++n)
		{
			delete[] H_lines[n];
			delete[] E_lines[n];
		}
		return false;
	}
	if ((E_numLines[0]!=H_numLines[0]) || (E_numLines[1]!=H_numLines[1]) || (E_numLines[2]!=H_numLines[2]))
	{
		cerr << "nf2ff::AnalyseFile: Error mesh dimensions don't agree" << endl;
		for (int n=0;n<3;++n)
		{
			delete[] H_lines[n];
			delete[] E_lines[n];
		}
		return false;
	}
	for (int n=0;n<3;++n)
		for (unsigned int m=0;m<E_numLines[n];++m)
			if (E_lines[n][m]!=H_lines[n][m])
			{
				cerr << "nf2ff::AnalyseFile: Error mesh lines don't agree" << endl;
				for (int n=0;n<3;++n)
				{
					delete[] H_lines[n];
					delete[] E_lines[n];
				}
				return false;
			}

	for (int n=0;n<3;++n)
		delete[] H_lines[n];

	m_DataIDs.push_back(E_file.ReadDataID());
	m_DataIDs.push_back(H_file.ReadDataID());

	bool closedAlpha = false;
	if (E_meshType==1)
		E_file.ReadAttribute("/Mesh", "closed_alpha", closedAlpha, true);

	if (m_Verbose>0)
		cerr << "nf2ff: Data-Size: " << E_numLines[0] << "x" << E_numLines[1] << "x"  << E_numLines[2] << endl;

	// test if FD data available or fallback to TD is necessary
	bool fallBack_TD=false;
	vector<float> FD_freq;
	if (E_file.ReadFrequencies(FD_freq)==false)
		fallBack_TD = true;
	if (FD_freq.size()>0)
	{
		vector<float> H_freq;
		if (H_file.ReadFrequencies(H_freq)==false)
		{
			cerr << "nf2ff::AnalyseFile: Error, number of FD data mismatch, fallback to TD data..." << endl;
			fallBack_TD = true;
		}
		else
		{
			for (size_t nf=0;nf<FD_freq.size();++nf)
				if (FD_freq.at(nf)!=H_freq.at(nf))
				{
					cerr << "nf2ff::AnalyseFile: Error, frequency data mismatch, fallback to TD data..." << endl;
					fallBack_TD = true;
					break;
				}
		}
	}
	else
		fallBack_TD = true;

	// search FD-data frequency index that matches requested nf2ff frequencies
	vector<size_t> FD_index;
	if (fallBack_TD==false)
	{
		FD_index.resize(m_freq.size(),-1);

		for (size_t n=0;n<m_freq.size();++n)
		{
			bool found=false;
			for (size_t nf=0;nf<FD_freq.size();++nf)
			{
				if (FD_freq.at(nf)==m_freq.at(n))
				{
					FD_index.at(n)=nf;
					found = true;
					break;
				}
			}
			if (found==false)
			{
				fallBack_TD=true;
				cerr << "nf2ff::AnalyseFile: Frequency " << m_freq.at(n) << " not found in FD data, general fallback to TD data..." << endl;
				break;
			}
		}
	}

	if (fallBack_TD)
	{
		vector<ArrayLib::ArrayNIJK<std::complex<float>>*> E_fd_data;
		vector<ArrayLib::ArrayNIJK<std::complex<float>>*> H_fd_data;

		if (m_Verbose>1)
			cerr << "nf2ff: calculate dft..." << endl;

		bool okE = CalcFDVectorDataFast(E_Field_file, m_freq, E_fd_data);
		if (!okE)
			okE = E_file.CalcFDVectorData(m_freq, E_fd_data);
		if (!okE)
		{
			for (int n=0;n<3;++n)
				delete[] E_lines[n];
			return false;
		}
		for (size_t fn=0;fn<E_fd_data.size();++fn)
		{
			if ((E_fd_data.at(fn)->extent(1)!=E_numLines[0]) || (E_fd_data.at(fn)->extent(2)!=E_numLines[1]) || (E_fd_data.at(fn)->extent(3)!=E_numLines[2]) )
			{
				cerr << E_fd_data.at(fn)->extent(1) << " != " << E_numLines[0]  << ", " <<  E_fd_data.at(fn)->extent(2) << " != " << E_numLines[1]  << ", " <<  E_fd_data.at(fn)->extent(3) << " != " << E_numLines[2] << endl;
				cerr << "nf2ff::AnalyseFile: E FD data size mismatch... " << endl;
				for (size_t f=0;f<E_fd_data.size();++f)
					delete E_fd_data.at(f);
				for (int n=0;n<3;++n)
					delete[] E_lines[n];
				return false;
			}
		}

		bool okH = CalcFDVectorDataFast(H_Field_file, m_freq, H_fd_data);
		if (!okH)
			okH = H_file.CalcFDVectorData(m_freq, H_fd_data);
		if (!okH)
		{
			for (size_t f=0;f<E_fd_data.size();++f)
				delete E_fd_data.at(f);
			for (int n=0;n<3;++n)
				delete[] E_lines[n];
			return false;
		}
		for (size_t fn=0;fn<H_fd_data.size();++fn)
		{
			if ((H_fd_data.at(fn)->extent(1)!=E_numLines[0]) || (H_fd_data.at(fn)->extent(2)!=E_numLines[1]) || (H_fd_data.at(fn)->extent(3)!=E_numLines[2]) )
			{
				cerr << H_fd_data.at(fn)->extent(1) << " != " << E_numLines[0]  << ", " <<  H_fd_data.at(fn)->extent(2) << " != " << E_numLines[1]  << ", " <<  H_fd_data.at(fn)->extent(3) << " != " << E_numLines[2] << endl;
				cerr << "nf2ff::AnalyseFile: H FD data size mismatch... " << endl;
				for (size_t f=0;f<E_fd_data.size();++f)
					delete E_fd_data.at(f);
				for (size_t f=0;f<H_fd_data.size();++f)
					delete H_fd_data.at(f);
				for (int n=0;n<3;++n)
					delete[] E_lines[n];
				return false;
			}
		}
		if (m_Verbose>0)
			cerr << "nf2ff: Analysing far-field for " <<  m_nf2ff.size() << " frequencies.  " << endl;

		const unsigned int totalThreads = m_nf2ff.empty() ? 1u : max(1u, m_nf2ff.at(0)->GetNumThreads());
		const size_t nFreq = m_nf2ff.size();
		bool ok = true;
		if (nFreq >= 4 && totalThreads > 1)
		{
			const unsigned int outerThreads = (unsigned int)min<size_t>(totalThreads, nFreq);
			vector<int> fnOk(nFreq, 1);
			nf2ff_parallel_range(nFreq, outerThreads, [&](unsigned int, size_t begin, size_t end) {
				for (size_t fn = begin; fn < end; ++fn)
				{
					unsigned int saved = m_nf2ff.at(fn)->GetNumThreads();
					m_nf2ff.at(fn)->SetNumThreads(1u);
					if (!m_nf2ff.at(fn)->AddPlane(E_lines, E_numLines, *E_fd_data.at(fn), *H_fd_data.at(fn), E_meshType, closedAlpha))
						fnOk[fn] = 0;
					m_nf2ff.at(fn)->SetNumThreads(saved);
				}
			});
			for (size_t fn = 0; fn < nFreq; ++fn)
				if (!fnOk[fn]) ok = false;
		}
		else
		{
			for (size_t fn=0;fn<nFreq;++fn)
			{
				if (m_Verbose>1)
					cerr << "nf2ff: f = " << m_freq.at(fn) << "Hz (" << fn+1 << "/" << m_freq.size() << ") ...";
				if (!m_nf2ff.at(fn)->AddPlane(E_lines, E_numLines, *E_fd_data.at(fn), *H_fd_data.at(fn), E_meshType, closedAlpha))
				{
					ok = false;
					break;
				}
				if (m_Verbose>1)
					cerr << " done." << endl;
			}
		}
		for (size_t f=0;f<E_fd_data.size();++f)
			delete E_fd_data.at(f);
		for (size_t f=0;f<H_fd_data.size();++f)
			delete H_fd_data.at(f);
		if (!ok)
		{
			for (int n=0;n<3;++n)
				delete[] E_lines[n];
			return false;
		}
	}
	else
	{
		H5FileGuard h5E(E_Field_file);
		H5FileGuard h5H(H_Field_file);
		const bool fastE = IsNonLegacyH5(h5E.id);
		const bool fastH = IsNonLegacyH5(h5H.id);

		const size_t nFreq = m_freq.size();
		const unsigned int totalThreads = m_nf2ff.empty() ? 1u : max(1u, m_nf2ff.at(0)->GetNumThreads());
		const size_t elemsPerField = (size_t)3 * E_numLines[0] * E_numLines[1] * E_numLines[2];
		const size_t bytesPerFreq = 2 * elemsPerField * sizeof(std::complex<float>);
		const size_t maxBatchBytes = 48ULL * 1024 * 1024;
		const size_t batchSize = (nFreq >= 4 && totalThreads > 1)
			? max<size_t>(1, min(nFreq, maxBatchBytes / max<size_t>(1, bytesPerFreq)))
			: 1;

		if (batchSize >= 4)
		{
			vector<ArrayLib::ArrayNIJK<std::complex<float>>> E_batch(batchSize);
			vector<ArrayLib::ArrayNIJK<std::complex<float>>> H_batch(batchSize);
			for (size_t bStart = 0; bStart < nFreq; bStart += batchSize)
			{
				const size_t bCount = min(batchSize, nFreq - bStart);
				for (size_t i = 0; i < bCount; ++i)
				{
					const size_t n = bStart + i;
					bool okE = fastE && ReadFDVectorFast(h5E.id, FD_index.at(n), E_batch[i]);
					if (!okE)
						okE = E_file.GetFDVectorData(FD_index.at(n), E_batch[i]);
					if (!okE)
					{
						for (int d=0;d<3;++d) delete[] E_lines[d];
						return false;
					}
					if ((E_batch[i].extent(1)!=E_numLines[0]) || (E_batch[i].extent(2)!=E_numLines[1]) || (E_batch[i].extent(3)!=E_numLines[2]))
					{
						cerr << "nf2ff::AnalyseFile: E- FD data size mismatch... " << endl;
						for (int d=0;d<3;++d) delete[] E_lines[d];
						return false;
					}

					bool okH = fastH && ReadFDVectorFast(h5H.id, FD_index.at(n), H_batch[i]);
					if (!okH)
						okH = H_file.GetFDVectorData(FD_index.at(n), H_batch[i]);
					if (!okH)
					{
						for (int d=0;d<3;++d) delete[] E_lines[d];
						return false;
					}
					if ((H_batch[i].extent(1)!=E_numLines[0]) || (H_batch[i].extent(2)!=E_numLines[1]) || (H_batch[i].extent(3)!=E_numLines[2]))
					{
						cerr << "nf2ff::AnalyseFile: H- FD data size mismatch... " << endl;
						for (int d=0;d<3;++d) delete[] E_lines[d];
						return false;
					}
				}

				const unsigned int outerThreads = (unsigned int)min<size_t>(totalThreads, bCount);
				vector<int> fnOk(bCount, 1);
				nf2ff_parallel_range(bCount, outerThreads, [&](unsigned int, size_t begin, size_t end) {
					for (size_t i = begin; i < end; ++i)
					{
						const size_t n = bStart + i;
						unsigned int saved = m_nf2ff.at(n)->GetNumThreads();
						m_nf2ff.at(n)->SetNumThreads(1u);
						if (!m_nf2ff.at(n)->AddPlane(E_lines, E_numLines, E_batch[i], H_batch[i], E_meshType, closedAlpha))
							fnOk[i] = 0;
						m_nf2ff.at(n)->SetNumThreads(saved);
					}
				});
				for (size_t i = 0; i < bCount; ++i)
				{
					if (!fnOk[i])
					{
						for (int d=0;d<3;++d) delete[] E_lines[d];
						return false;
					}
				}
			}
		}
		else
		{
			ArrayLib::ArrayNIJK<std::complex<float>> E_fd_data;
			ArrayLib::ArrayNIJK<std::complex<float>> H_fd_data;
			for (size_t n=0;n<nFreq;++n)
			{
				bool okE = fastE && ReadFDVectorFast(h5E.id, FD_index.at(n), E_fd_data);
				if (!okE)
					okE = E_file.GetFDVectorData(FD_index.at(n), E_fd_data);
				if (!okE)
				{
					for (int d=0;d<3;++d)
						delete[] E_lines[d];
					return false;
				}
				if ((E_fd_data.extent(1)!=E_numLines[0]) || (E_fd_data.extent(2)!=E_numLines[1]) || (E_fd_data.extent(3)!=E_numLines[2]) )
				{
					cerr << E_fd_data.extent(1) << " != " << E_numLines[0]  << ", " <<  E_fd_data.extent(2) << " != " << E_numLines[1]  << ", " <<  E_fd_data.extent(3) << " != " << E_numLines[2] << endl;
					cerr << "nf2ff::AnalyseFile: E- FD data size mismatch... " << endl;
					for (int d=0;d<3;++d)
						delete[] E_lines[d];
					return false;
				}

				bool okH = fastH && ReadFDVectorFast(h5H.id, FD_index.at(n), H_fd_data);
				if (!okH)
					okH = H_file.GetFDVectorData(FD_index.at(n), H_fd_data);
				if (!okH)
				{
					for (int d=0;d<3;++d)
						delete[] E_lines[d];
					return false;
				}
				if ((H_fd_data.extent(1)!=E_numLines[0]) || (H_fd_data.extent(2)!=E_numLines[1]) || (H_fd_data.extent(3)!=E_numLines[2]) )
				{
					cerr << H_fd_data.extent(1) << " != " << E_numLines[0]  << ", " <<  H_fd_data.extent(2) << " != " << E_numLines[1]  << ", " <<  H_fd_data.extent(3) << " != " << E_numLines[2] << endl;
					cerr << "nf2ff::AnalyseFile: H- FD data size mismatch... " << endl;
					for (int d=0;d<3;++d)
						delete[] E_lines[d];
					return false;
				}

				if (m_Verbose>1)
					cerr << "nf2ff: f = " << m_freq.at(n) << "Hz (" << n+1 << "/" << m_freq.size() << ") ...";
				if (!m_nf2ff.at(n)->AddPlane(E_lines, E_numLines, E_fd_data, H_fd_data, E_meshType, closedAlpha))
				{
					for (int d=0;d<3;++d)
						delete[] E_lines[d];
					return false;
				}
				if (m_Verbose>1)
					cerr << " done." << endl;
			}
		}
	}

	for (int n=0;n<3;++n)
		delete[] E_lines[n];

	return true;
}

bool nf2ff::Write2HDF5(string filename)
{
	HDF5_File_Writer hdf_file(filename);

	//write mesh information
	hdf_file.SetCurrentGroup("/Mesh");
	size_t meshsize[1]={m_numTheta};
	if (hdf_file.WriteData(string("theta"),m_theta,1,meshsize)==false)
		return false;
	meshsize[0]=m_numPhi;
	if (hdf_file.WriteData(string("phi"),m_phi,1,meshsize)==false)
		return false;
	meshsize[0]=1;
	float rad[1]={m_radius};
	if (hdf_file.WriteData(string("r"),rad,1,meshsize)==false)
		return false;

	float attr_value = 2;
	hdf_file.WriteAttribute("/Mesh", "MeshType", &attr_value, 1);

	hdf_file.WriteAttribute("/", "openEMS_HDF5_version", OPENEMS_HDF5_VERSION);
	if (m_legacy_fmt)
		hdf_file.WriteAttribute("/", "legacy_fmt", true);

	//write field data, as one complex dataset per frequency, stored (theta,phi).
	//the legacy format splits the complex data into a real and an imaginary
	//dataset and stores them (phi,theta), the only layout Octave can read.
	size_t dim = 2;
	size_t datasize[2]={m_numTheta,m_numPhi};
	size_t legacy_datasize[2]={m_numPhi,m_numTheta};
	//buffer to transpose into, needed for the legacy format only
	double* buffer = NULL;
	if (m_legacy_fmt)
		buffer = new double[m_numTheta*m_numPhi];
	ArrayLib::ArrayIJ<std::complex<double> >* field_data;
	string field_names[2]={"E_theta", "E_phi"};
	for (int n=0;n<2;++n)
	{
		hdf_file.SetCurrentGroup("/nf2ff/" + field_names[n] + "/FD");
		for (size_t fn=0;fn<m_freq.size();++fn)
		{
			stringstream ss;
			ss << "f" << fn;
			if (n==0)
				field_data = m_nf2ff.at(fn)->GetETheta();
			else
				field_data = m_nf2ff.at(fn)->GetEPhi();

			bool success = true;
			if (m_legacy_fmt)
			{
				size_t pos = 0;
				for (size_t j=0;j<m_numPhi;++j)
					for (size_t i=0;i<m_numTheta;++i)
					{
						buffer[pos++]=real((*field_data)(i, j));
					}
				success = hdf_file.WriteData(ss.str() + "_real",buffer,dim,legacy_datasize);

				pos = 0;
				for (size_t j=0;j<m_numPhi;++j)
					for (size_t i=0;i<m_numTheta;++i)
					{
						buffer[pos++]=imag((*field_data)(i, j));
					}
				success &= hdf_file.WriteData(ss.str() + "_imag",buffer,dim,legacy_datasize);
			}
			else
				success = hdf_file.WriteData(ss.str(),field_data->data(),dim,datasize);

			if (success==false)
			{
				delete[] buffer;
				cerr << "nf2ff::Write2HDF5: Error writing field data" << endl;
				return false;
			}
		}
	}

	//dump radiated power
	hdf_file.SetCurrentGroup("/nf2ff/P_rad/FD");
	for (size_t fn=0;fn<m_freq.size();++fn)
	{
		stringstream ss;
		ss << "f" << fn;
		ArrayLib::ArrayIJ<double>* rad_power = m_nf2ff.at(fn)->GetRadPower();

		bool success = true;
		if (m_legacy_fmt)
		{
			size_t pos = 0;
			for (size_t j=0;j<m_numPhi;++j)
				for (size_t i=0;i<m_numTheta;++i)
				{
					buffer[pos++]=(*rad_power)(i, j);
				}
			success = hdf_file.WriteData(ss.str(),buffer,dim,legacy_datasize);
		}
		else
			success = hdf_file.WriteData(ss.str(),rad_power->data(),dim,datasize);

		if (success==false)
		{
			delete[] buffer;
			cerr << "nf2ff::Write2HDF5: Error writing field data" << endl;
			return false;
		}
	}
	delete[] buffer;

	//write frequency attribute
	hdf_file.WriteAttribute("/nf2ff", "Frequency",m_freq);

	//what this result was calculated from
	if (m_DataIDs.size()>0)
		hdf_file.WriteAttribute("/nf2ff", "RecordedDataIDs", m_DataIDs);

	buffer = new double[m_freq.size()];
	//write radiated power attribute
	for (size_t fn=0;fn<m_freq.size();++fn)
		buffer[fn] = GetTotalRadPower(fn);
	hdf_file.WriteAttribute("/nf2ff", "Prad",buffer,m_freq.size());
	delete[] buffer;

	//write max directivity attribute
	buffer = new double[m_freq.size()];
	for (size_t fn=0;fn<m_freq.size();++fn)
		buffer[fn] = GetMaxDirectivity(fn);
	hdf_file.WriteAttribute("/nf2ff", "Dmax",buffer,m_freq.size());
	delete[] buffer;

	if (m_permittivity.size()>0)
	{
		buffer = new double[m_permittivity.size()];
		for (size_t n=0;n<m_permittivity.size();++n)
			buffer[n] = m_permittivity.at(n);
		hdf_file.WriteAttribute("/nf2ff", "Eps_r",buffer,m_permittivity.size());
		delete[] buffer;
	}

	if (m_permeability.size()>0)
	{
		buffer = new double[m_permeability.size()];
		for (size_t n=0;n<m_permeability.size();++n)
			buffer[n] = m_permeability.at(n);
		hdf_file.WriteAttribute("/nf2ff", "Mue_r",buffer,m_permeability.size());
		delete[] buffer;
	}

	return true;
}
