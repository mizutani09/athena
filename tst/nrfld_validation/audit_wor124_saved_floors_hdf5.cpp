// Read-only saved-state temperature-floor audit for WOR-124.
#include <hdf5.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 2) return 2;
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  std::cout << "cycle,time_code,path,min_Tgas_K,cells_le_5p03K,cells_lt_10K,"
               "cells_lt_13K,cells,status\n";
  for (int a=1; a<argc; ++a) {
    try {
      const hid_t f=H5Fopen(argv[a],H5F_ACC_RDONLY,H5P_DEFAULT);
      if (f<0) throw std::runtime_error("open");
      const hid_t vn=H5Aopen(f,"VariableNames",H5P_DEFAULT);
      if (vn<0) throw std::runtime_error("VariableNames");
      const hid_t vs=H5Aget_space(vn), vt=H5Aget_type(vn);
      hsize_t vd[1]; H5Sget_simple_extent_dims(vs,vd,nullptr);
      const size_t width=H5Tget_size(vt);
      std::vector<char> names(vd[0]*width);
      if (H5Aread(vn,vt,names.data())<0) throw std::runtime_error("names read");
      int ti=-1;
      for (hsize_t i=0; i<vd[0]; ++i)
        if (std::string(names.data()+i*width)=="Tgas_K") ti=static_cast<int>(i);
      H5Tclose(vt); H5Sclose(vs); H5Aclose(vn);
      if (ti<0) throw std::runtime_error("Tgas_K");
      const hid_t d=H5Dopen2(f,"hydro",H5P_DEFAULT);
      const hid_t fs=H5Dget_space(d);
      hsize_t dims[5]; H5Sget_simple_extent_dims(fs,dims,nullptr);
      hsize_t start[5]={static_cast<hsize_t>(ti),0,0,0,0};
      hsize_t count[5]={1,dims[1],dims[2],dims[3],dims[4]};
      if (H5Sselect_hyperslab(fs,H5S_SELECT_SET,start,nullptr,count,nullptr)<0)
        throw std::runtime_error("hyperslab");
      const hid_t ms=H5Screate_simple(5,count,nullptr);
      const size_t n=dims[1]*dims[2]*dims[3]*dims[4];
      std::vector<float> temp(n);
      if (H5Dread(d,H5T_NATIVE_FLOAT,ms,fs,H5P_DEFAULT,temp.data())<0)
        throw std::runtime_error("Tgas read");
      H5Sclose(ms); H5Sclose(fs); H5Dclose(d);
      int cycle=0; double time=0.0;
      hid_t at=H5Aopen(f,"NumCycles",H5P_DEFAULT);
      H5Aread(at,H5T_NATIVE_INT,&cycle); H5Aclose(at);
      at=H5Aopen(f,"Time",H5P_DEFAULT);
      H5Aread(at,H5T_NATIVE_DOUBLE,&time); H5Aclose(at);
      H5Fclose(f);
      const float lo=*std::min_element(temp.begin(),temp.end());
      const size_t c5=std::count_if(temp.begin(),temp.end(),
                                   [](float x){return x<=5.03f;});
      const size_t c10=std::count_if(temp.begin(),temp.end(),
                                    [](float x){return x<10.0f;});
      const size_t c13=std::count_if(temp.begin(),temp.end(),
                                    [](float x){return x<13.0f;});
      const bool valid=std::all_of(temp.begin(),temp.end(),
                                   [](float x){return std::isfinite(x);});
      std::cout << cycle << ',' << std::setprecision(17) << time << ',' << argv[a]
                << ',' << lo << ',' << c5 << ',' << c10 << ',' << c13
                << ',' << n << ',' << (valid?"PASS":"NONFINITE") << '\n';
    } catch (const std::exception &e) {
      std::cerr << "FAIL " << argv[a] << ' ' << e.what() << '\n';
      return 1;
    }
  }
}
