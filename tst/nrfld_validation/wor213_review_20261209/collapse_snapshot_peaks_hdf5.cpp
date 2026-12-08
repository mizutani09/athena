// Read only rho_cgs and Tgas_K hyperslabs from archived accepted WOR-124 HDF.
// Build with a C++ HDF5 compiler/linker. The exact XD command is in
// collapse_archive_peaks.sbatch.
#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(herr_t status, const char *what) {
  if (status < 0) throw std::runtime_error(what);
}

template<typename T> T attr(hid_t file, const char *name, hid_t type) {
  hid_t a = H5Aopen(file, name, H5P_DEFAULT);
  if (a < 0) throw std::runtime_error(std::string("missing attribute ") + name);
  T value{};
  check(H5Aread(a, type, &value), "attribute read");
  H5Aclose(a);
  return value;
}

std::vector<std::string> names(hid_t file) {
  hid_t a = H5Aopen(file, "VariableNames", H5P_DEFAULT);
  if (a < 0) throw std::runtime_error("missing VariableNames");
  hid_t space = H5Aget_space(a), type = H5Aget_type(a);
  hsize_t dims[1];
  if (H5Sget_simple_extent_ndims(space) != 1)
    throw std::runtime_error("VariableNames rank");
  H5Sget_simple_extent_dims(space, dims, nullptr);
  const std::size_t width = H5Tget_size(type);
  std::vector<char> raw(dims[0]*width, 0);
  check(H5Aread(a, type, raw.data()), "VariableNames read");
  std::vector<std::string> result;
  for (hsize_t j = 0; j < dims[0]; ++j)
    result.emplace_back(raw.data()+j*width);
  H5Tclose(type); H5Sclose(space); H5Aclose(a);
  return result;
}

std::vector<double> field(hid_t file, int variable, hsize_t &blocks,
                          hsize_t &nz, hsize_t &ny, hsize_t &nx) {
  hid_t d = H5Dopen2(file, "hydro", H5P_DEFAULT);
  if (d < 0) throw std::runtime_error("missing hydro dataset");
  hid_t fspace = H5Dget_space(d);
  hsize_t dims[5];
  if (H5Sget_simple_extent_ndims(fspace) != 5)
    throw std::runtime_error("hydro rank");
  H5Sget_simple_extent_dims(fspace, dims, nullptr);
  blocks=dims[1]; nz=dims[2]; ny=dims[3]; nx=dims[4];
  if (variable >= static_cast<int>(dims[0]))
    throw std::runtime_error("variable index outside hydro");
  hsize_t start[5] = {static_cast<hsize_t>(variable),0,0,0,0};
  hsize_t count[5] = {1,blocks,nz,ny,nx};
  check(H5Sselect_hyperslab(fspace,H5S_SELECT_SET,start,nullptr,count,nullptr),
        "hydro hyperslab");
  hid_t mspace = H5Screate_simple(5,count,nullptr);
  std::vector<double> values(blocks*nz*ny*nx);
  check(H5Dread(d,H5T_NATIVE_DOUBLE,mspace,fspace,H5P_DEFAULT,values.data()),
        "hydro read");
  H5Sclose(mspace); H5Sclose(fspace); H5Dclose(d);
  return values;
}

std::vector<double> coordinate(hid_t file, const char *name, hsize_t blocks,
                               hsize_t width) {
  hid_t d = H5Dopen2(file,name,H5P_DEFAULT);
  if (d < 0) throw std::runtime_error(std::string("missing ")+name);
  hid_t space=H5Dget_space(d);
  hsize_t dims[2];
  if (H5Sget_simple_extent_ndims(space)!=2)
    throw std::runtime_error("coordinate rank");
  H5Sget_simple_extent_dims(space,dims,nullptr);
  if (dims[0]!=blocks || dims[1]!=width)
    throw std::runtime_error("coordinate shape");
  std::vector<double> result(blocks*width);
  check(H5Dread(d,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,
                result.data()),"coordinate read");
  H5Sclose(space); H5Dclose(d);
  return result;
}

void inspect(const std::string &path) {
  hid_t file=H5Fopen(path.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT);
  if (file<0) throw std::runtime_error("cannot open "+path);
  const auto n=names(file);
  const auto rho_it=std::find(n.begin(),n.end(),"rho_cgs");
  const auto temp_it=std::find(n.begin(),n.end(),"Tgas_K");
  if (rho_it==n.end() || temp_it==n.end())
    throw std::runtime_error("missing rho_cgs/Tgas_K");
  hsize_t blocks,nz,ny,nx,b2,z2,y2,x2;
  const auto rho=field(file,rho_it-n.begin(),blocks,nz,ny,nx);
  const auto temp=field(file,temp_it-n.begin(),b2,z2,y2,x2);
  if (blocks!=b2 || nz!=z2 || ny!=y2 || nx!=x2)
    throw std::runtime_error("field shape mismatch");
  const auto rindex=std::max_element(rho.begin(),rho.end())-rho.begin();
  const auto tindex=std::max_element(temp.begin(),temp.end())-temp.begin();
  const auto x1=coordinate(file,"x1v",blocks,nx);
  const auto x2v=coordinate(file,"x2v",blocks,ny);
  const auto x3=coordinate(file,"x3v",blocks,nz);
  auto position=[&](std::size_t index) {
    const std::size_t i=index%nx; index/=nx;
    const std::size_t j=index%ny; index/=ny;
    const std::size_t k=index%nz; index/=nz;
    const std::size_t b=index;
    return std::vector<double>{x1[b*nx+i],x2v[b*ny+j],x3[b*nz+k]};
  };
  const auto rp=position(rindex),tp=position(tindex);
  const double separation=std::sqrt(std::pow(rp[0]-tp[0],2)
                                    +std::pow(rp[1]-tp[1],2)
                                    +std::pow(rp[2]-tp[2],2));
  const int cycle=attr<int>(file,"NumCycles",H5T_NATIVE_INT);
  const double time=attr<double>(file,"Time",H5T_NATIVE_DOUBLE);
  std::cout<<cycle<<','<<std::setprecision(17)<<time<<','<<rho[rindex]<<','
           <<temp[rindex]<<','<<temp[tindex]<<','<<rho[tindex]<<','
           <<separation<<','<<rp[0]<<','<<rp[1]<<','<<rp[2]<<','
           <<tp[0]<<','<<tp[1]<<','<<tp[2]<<','<<path<<'\n';
  H5Fclose(file);
}
}

int main(int argc,char **argv) {
  if (argc<2) return 2;
  H5Eset_auto2(H5E_DEFAULT,nullptr,nullptr);
  std::cout<<"cycle,time_code,rho_max_g_cm3,T_at_rho_max_K,Tmax_K,"
           <<"rho_at_Tmax_g_cm3,peak_separation_AU,rho_x_AU,rho_y_AU,"
           <<"rho_z_AU,Tmax_x_AU,Tmax_y_AU,Tmax_z_AU,source_file\n";
  for (int j=1;j<argc;++j) {
    try { inspect(argv[j]); }
    catch (const std::exception &e) {
      std::cerr<<"FAIL "<<argv[j]<<" "<<e.what()<<'\n'; return 1;
    }
  }
}
