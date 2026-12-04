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

  double Rosseland(double density, double temperature) const {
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
      return log_rosseland_[density_index*log_temperature_.size()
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

  std::vector<double> logrho_, log_temperature_, log_rosseland_;
};

struct Bin {
  double inner_rsun;
  double outer_rsun;
  std::size_t samples = 0;
  std::size_t supercritical = 0;
  double ratio_sum = 0.0;
  double ratio_max = 0.0;
  double diffusion_fraction_sum = 0.0;
  double convective_mach_sum = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: " << argv[0]
              << " OPACITY.h5 STRATIFICATION.csv LUMINOSITY_ERG_S OUTPUT.csv"
                 " [HEATING_RADIUS_CM]\n";
    return EXIT_FAILURE;
  }
  try {
    const OpacityTable opacity(argv[1]);
    std::ifstream input(argv[2]);
    if (!input) throw std::runtime_error("cannot open stratification CSV");
    const double luminosity = std::stod(argv[3]);
    const double heating_radius = argc == 6 ? std::stod(argv[5]) : 0.0;
    if (!(luminosity > 0.0)) throw std::runtime_error("nonpositive luminosity");
    std::string line;
    std::getline(input, line);
    const std::vector<std::string> header = Split(line);
    std::map<std::string, std::size_t> columns;
    for (std::size_t i = 0; i < header.size(); ++i) columns[header[i]] = i;
    const std::size_t radius_column = Column(columns, "radius_cm");
    const std::size_t density_column = Column(columns, "density_g_cm3");
    const std::size_t pressure_column = Column(columns, "total_pressure_dyn_cm2");
    const std::size_t temperature_column = Column(columns, "temperature_k");
    const std::size_t adiabatic_column = Column(columns, "mixture_nabla_ad");
    const std::size_t gamma1_column = Column(columns, "mixture_gamma1");
    const std::size_t profile_column = Column(columns, "profile_nabla");
    const std::size_t gravity_column = Column(
        columns, "effective_gravity_cm_s2");
    std::ofstream output(argv[4]);
    if (!output) throw std::runtime_error("cannot open output CSV");
    output << "radius_cm,radius_Rsun,density_g_cm3,temperature_K,"
              "pressure_dyn_cm2,rosseland_cm2_g,nabla_ad,nabla_profile,"
              "nabla_rad,nabla_rad_over_nabla_ad,"
              "diffusive_luminosity_over_local,local_luminosity_erg_s,"
              "diffusive_luminosity_erg_s,convective_velocity_scale_cm_s,"
              "sound_speed_cm_s,convective_mach_scale\n"
           << std::scientific << std::setprecision(12);
    std::vector<Bin> bins = {
      {0.0, 20.0}, {20.0, 50.0}, {50.0, 65.0}, {65.0, 100.0},
      {100.0, 200.0}, {200.0, 400.0}, {400.0, 800.0}
    };
    while (std::getline(input, line)) {
      if (line.empty()) continue;
      const std::vector<std::string> fields = Split(line);
      const double radius = std::stod(fields[radius_column]);
      const double density = std::stod(fields[density_column]);
      const double pressure = std::stod(fields[pressure_column]);
      const double temperature = std::stod(fields[temperature_column]);
      const double nabla_ad = std::stod(fields[adiabatic_column]);
      const double gamma1 = std::stod(fields[gamma1_column]);
      const double nabla_profile = std::stod(fields[profile_column]);
      const double gravity = std::stod(fields[gravity_column]);
      if (!(radius > 0.0) || !(gravity > 0.0)
          || !std::isfinite(nabla_profile)) continue;
      const double kappa = opacity.Rosseland(density, temperature);
      if (!(kappa > 0.0)) continue;
      const double enclosed_luminosity = luminosity
          *EnclosedLuminosityFraction(radius, heating_radius);
      const double nabla_rad = 3.0*kappa*enclosed_luminosity*pressure
          /(16.0*kPi*kRadiationConstant*kSpeedOfLight*radius*radius
            *std::pow(temperature, 4)*gravity);
      const double ratio = nabla_rad/nabla_ad;
      const double diffusion_fraction = nabla_profile/nabla_rad;
      const double diffusive_luminosity = enclosed_luminosity
          *diffusion_fraction;
      const double convective_luminosity = std::max(
          0.0, enclosed_luminosity-diffusive_luminosity);
      const double convective_velocity = std::cbrt(convective_luminosity
          /(4.0*kPi*radius*radius*density));
      const double sound_speed = std::sqrt(gamma1*pressure/density);
      const double convective_mach = convective_velocity/sound_speed;
      const double radius_rsun = radius/kSolarRadiusCm;
      output << radius << ',' << radius_rsun << ',' << density << ','
             << temperature << ',' << pressure << ',' << kappa << ','
             << nabla_ad << ',' << nabla_profile << ',' << nabla_rad << ','
             << ratio << ',' << diffusion_fraction << ','
             << enclosed_luminosity << ',' << diffusive_luminosity << ','
             << convective_velocity << ',' << sound_speed << ','
             << convective_mach << '\n';
      for (Bin& bin : bins) {
        if (radius_rsun >= bin.inner_rsun && radius_rsun < bin.outer_rsun) {
          ++bin.samples;
          if (ratio > 1.0) ++bin.supercritical;
          bin.ratio_sum += ratio;
          bin.ratio_max = std::max(bin.ratio_max, ratio);
          bin.diffusion_fraction_sum += diffusion_fraction;
          bin.convective_mach_sum += convective_mach;
        }
      }
    }
    std::cout << std::scientific << std::setprecision(6);
    for (const Bin& bin : bins) {
      if (bin.samples == 0) continue;
      std::cout << bin.inner_rsun << '-' << bin.outer_rsun
                << " Rsun samples=" << bin.samples
                << " supercritical_fraction="
                << static_cast<double>(bin.supercritical)/bin.samples
                << " mean_nabla_rad_over_ad=" << bin.ratio_sum/bin.samples
                << " max_nabla_rad_over_ad=" << bin.ratio_max
                << " mean_Ldiff_over_L="
                << bin.diffusion_fraction_sum/bin.samples
                << " mean_convective_mach_scale="
                << bin.convective_mach_sum/bin.samples << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << "audit_radiative_transport: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
