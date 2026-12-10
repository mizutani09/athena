// Read only density, gravitational potential, and Poisson defect hyperslabs.
// No simulation or restart is modified.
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
  const auto rho_it=std::find(n.begin(),n.end(),"dens");
  const auto phi_it=std::find(n.begin(),n.end(),"phi");
  const auto defect_it=std::find(n.begin(),n.end(),"defect-phi");
  if (rho_it==n.end() || phi_it==n.end() || defect_it==n.end())
    throw std::runtime_error("missing dens/phi/defect-phi");
  hsize_t blocks,nz,ny,nx,b2,z2,y2,x2,b3,z3,y3,x3_dim;
  const auto rho=field(file,rho_it-n.begin(),blocks,nz,ny,nx);
  const auto phi=field(file,phi_it-n.begin(),b2,z2,y2,x2);
  const auto defect=field(file,defect_it-n.begin(),b3,z3,y3,x3_dim);
  if (blocks!=b2 || nz!=z2 || ny!=y2 || nx!=x2)
    throw std::runtime_error("field shape mismatch");
  if (blocks!=b3 || nz!=z3 || ny!=y3 || nx!=x3_dim)
    throw std::runtime_error("defect shape mismatch");
  const auto rindex=std::max_element(rho.begin(),rho.end())-rho.begin();
  const auto pindex=std::min_element(phi.begin(),phi.end())-phi.begin();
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
  const auto rp=position(rindex),pp=position(pindex);
  const double separation=std::sqrt(std::pow(rp[0]-pp[0],2)
                                    +std::pow(rp[1]-pp[1],2)
                                    +std::pow(rp[2]-pp[2],2));
  const double au=1.495978707e13;
  const double four_pi_g=4.0*std::acos(-1.0)*6.67430e-8*1e-18
                          *au*au/(1e-9/1e-18);
  long double defect2[3]={},source2[3]={},com_mass[2]={};
  long double com_x[2]={},com_y[2]={},com_z[2]={};
  for (std::size_t q=0;q<rho.size();++q) {
    std::size_t t=q;
    const std::size_t i=t%nx; t/=nx;
    const std::size_t j=t%ny; t/=ny;
    const std::size_t k=t%nz; t/=nz;
    const std::size_t b=t;
    const double x=x1[b*nx+i], y=x2v[b*ny+j], z=x3[b*nz+k];
    const double r=std::sqrt(x*x+y*y+z*z);
    const double dx=x1[b*nx+1]-x1[b*nx], vol=dx*dx*dx;
    const double src=(r<=3093.75 ? four_pi_g*rho[q] : 0.0);
    defect2[0]+=vol*defect[q]*defect[q];
    source2[0]+=vol*src*src;
    if (r<=5.0) {
      defect2[1]+=vol*defect[q]*defect[q];
      source2[1]+=vol*src*src;
    }
    if (r<=0.05) {
      defect2[2]+=vol*defect[q]*defect[q];
      source2[2]+=vol*src*src;
    }
    for (int c=0;c<2;++c) {
      if (r>(c==0?0.1:1.0)) continue;
      const double mass=rho[q]*vol;
      com_mass[c]+=mass;
      com_x[c]+=mass*x; com_y[c]+=mass*y; com_z[c]+=mass*z;
    }
  }
  auto ratio=[&](int i)->double {
    return source2[i]>0 ? std::sqrt(defect2[i]/source2[i]) : -1.0;
  };
  const int cycle=attr<int>(file,"NumCycles",H5T_NATIVE_INT);
  const double time=attr<double>(file,"Time",H5T_NATIVE_DOUBLE);
  std::cout<<cycle<<','<<std::setprecision(17)<<time<<','<<rho[rindex]<<','
           <<phi[pindex]<<','<<ratio(0)<<','<<ratio(1)<<','<<ratio(2)<<','
           <<separation<<','<<rp[0]<<','<<rp[1]<<','<<rp[2]<<','
           <<pp[0]<<','<<pp[1]<<','<<pp[2]<<','
           <<(com_mass[0]>0?com_x[0]/com_mass[0]:0)<<','
           <<(com_mass[0]>0?com_y[0]/com_mass[0]:0)<<','
           <<(com_mass[0]>0?com_z[0]/com_mass[0]:0)<<','
           <<(com_mass[1]>0?com_x[1]/com_mass[1]:0)<<','
           <<(com_mass[1]>0?com_y[1]/com_mass[1]:0)<<','
           <<(com_mass[1]>0?com_z[1]/com_mass[1]:0)<<','
           <<path<<'\n';
  H5Fclose(file);
}
}

int main(int argc,char **argv) {
  if (argc<2) return 2;
  H5Eset_auto2(H5E_DEFAULT,nullptr,nullptr);
  std::cout<<"cycle,time_code,rho_max_code,phi_min_code,defect_source_rms_global,"
           <<"defect_source_rms_5AU,defect_source_rms_0p05AU,"
           <<"peak_phi_separation_AU,rho_x_AU,rho_y_AU,rho_z_AU,"
           <<"phi_x_AU,phi_y_AU,phi_z_AU,COM_0p1_x_AU,COM_0p1_y_AU,"
           <<"COM_0p1_z_AU,COM_1_x_AU,COM_1_y_AU,COM_1_z_AU,source_file\n";
  for (int j=1;j<argc;++j) {
    try { inspect(argv[j]); }
    catch (const std::exception &e) {
      std::cerr<<"FAIL "<<argv[j]<<" "<<e.what()<<'\n'; return 1;
    }
  }
}
