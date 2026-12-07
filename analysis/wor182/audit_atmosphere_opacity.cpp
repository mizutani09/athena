// Evaluate whether a spherical LTE profile can carry an imposed luminosity
// by Rosseland diffusion without exceeding its adiabatic temperature gradient.

#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kRadiationConstant = 7.5657e-15;
constexpr double kSpeedOfLight = 2.99792458e10;
constexpr double kSolarRadiusCm = 6.957e10;
constexpr double kPi = 3.141592653589793238462643383279502884;

double EnclosedLuminosityFraction(double radius, double heating_radius) {
  if (!(heating_radius > 0.0) || radius >= heating_radius) return 1.0;
  const double u = radius/heating_radius;
  // Integral of u^2(1-u^2)^2 divided by its value 8/105 at u=1.
  return (105.0/8.0)*(std::pow(u, 3)/3.0-2.0*std::pow(u, 5)/5.0
                       +std::pow(u, 7)/7.0);
}

std::vector<std::string> Split(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) fields.push_back(field);
  return fields;
}

std::size_t Column(const std::map<std::string, std::size_t>& columns,
                   const std::string& name) {
  const auto found = columns.find(name);
  if (found == columns.end()) throw std::runtime_error("missing column "+name);
  return found->second;
}

std::vector<double> ReadDataset(hid_t file, const std::string& path,
                                std::vector<hsize_t>* dimensions) {
  const hid_t dataset = H5Dopen2(file, path.c_str(), H5P_DEFAULT);
  if (dataset < 0) throw std::runtime_error("cannot open HDF5 dataset "+path);
  const hid_t space = H5Dget_space(dataset);
  if (space < 0) {
    H5Dclose(dataset);
    throw std::runtime_error("cannot inspect HDF5 dataset "+path);
  }
  const int rank = H5Sget_simple_extent_ndims(space);
  dimensions->assign(static_cast<std::size_t>(rank), 0);
  H5Sget_simple_extent_dims(space, dimensions->data(), nullptr);
  std::size_t size = 1;
  for (const hsize_t dimension : *dimensions) {
    size *= static_cast<std::size_t>(dimension);
  }
  std::vector<double> values(size, 0.0);
  if (H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
              values.data()) < 0) {
    H5Sclose(space);
    H5Dclose(dataset);
    throw std::runtime_error("cannot read HDF5 dataset "+path);
  }
  H5Sclose(space);
  H5Dclose(dataset);
  return values;
}

class OpacityTable {
 public:
  explicit OpacityTable(const std::string& path) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) throw std::runtime_error("cannot open opacity table "+path);
    try {
      std::vector<hsize_t> rho_shape, temperature_shape, opacity_shape;
      logrho_ = ReadDataset(file, "/axes/log10_density", &rho_shape);
      log_temperature_ = ReadDataset(
          file, "/axes/log10_temperature", &temperature_shape);
      log_planck_ = ReadDataset(file, "/kappa/log10_planck", &opacity_shape);
      log_rosseland_ = ReadDataset(
          file, "/kappa/log10_rosseland", &opacity_shape);
      if (rho_shape.size() != 1 || temperature_shape.size() != 1
          || opacity_shape.size() != 2
          || opacity_shape[0] != rho_shape[0]
          || opacity_shape[1] != temperature_shape[0]) {
        throw std::runtime_error("unexpected opacity-table dimensions");
      }
      H5Fclose(file);
    } catch (...) {
      H5Fclose(file);
      throw;
    }
  }

  double Evaluate(double density, double temperature, bool planck) const {
    const double x = std::log10(density);
    const double y = std::log10(temperature);
    if (x < logrho_.front() || x > logrho_.back()
        || y < log_temperature_.front() || y > log_temperature_.back()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const std::size_t i = Interval(logrho_, x);
    const std::size_t j = Interval(log_temperature_, y);
    const double fx = (x-logrho_[i])/(logrho_[i+1]-logrho_[i]);
    const double fy = (y-log_temperature_[j])
        /(log_temperature_[j+1]-log_temperature_[j]);
    auto value = [&](std::size_t density_index,
                     std::size_t temperature_index) {
      return (planck ? log_planck_ : log_rosseland_)[density_index*log_temperature_.size()
                             +temperature_index];
    };
    const double lower = (1.0-fy)*value(i, j)+fy*value(i, j+1);
    const double upper = (1.0-fy)*value(i+1, j)+fy*value(i+1, j+1);
    return std::pow(10.0, (1.0-fx)*lower+fx*upper);
  }

 private:
  static std::size_t Interval(const std::vector<double>& axis, double value) {
    const auto upper = std::upper_bound(axis.begin(), axis.end(), value);
    if (upper == axis.begin()) return 0;
    if (upper == axis.end()) return axis.size()-2;
    return static_cast<std::size_t>(upper-axis.begin()-1);
  }

  std::vector<double> logrho_, log_temperature_, log_rosseland_, log_planck_;
};

}  // namespace
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    const OpacityTable table(argv[1]);
    std::cout << "rho_g_cm3,T_K,kappa_P_cm2_g,kappa_R_cm2_g,tauP_dx18p75Rsun,tauR_dx18p75Rsun\n";
    std::cout << std::scientific << std::setprecision(10);
    for (double rho : {1.7e-12, 1.7e-11, 1.0e-10, 1.0e-9}) {
      for (double temp : {316.228, 500., 800., 1000., 1500., 2000., 3000., 4000., 6000., 8000., 10000.}) {
        const double kp=table.Evaluate(rho,temp,true);
        const double kr=table.Evaluate(rho,temp,false);
        std::cout << rho << ',' << temp << ',' << kp << ',' << kr << ','
                  << kp*rho*18.75*6.957e10 << ',' << kr*rho*18.75*6.957e10 << '\n';
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
