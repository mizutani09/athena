// Audit the thermodynamic stratification produced when a gamma-law SCF
// density/total-pressure profile is split into a tabulated material EOS and
// LTE radiation.  This is intentionally standalone so it can be run without
// configuring or linking Athena++.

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
constexpr double kDynamicalTimeSeconds = 1.03413107e7;

struct AdiabaticDerivatives {
  double nabla;
  double gamma1;
};

struct MaterialState {
  double pressure;
  double energy_density;
  double temperature;
  double entropy;
  double nabla_ad;
};

class EosTable {
 public:
  explicit EosTable(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open EOS table " + path);
    std::vector<std::string> tokens;
    std::string line, token;
    while (std::getline(input, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream stream(line);
      while (stream >> token) tokens.push_back(token);
    }
    std::size_t cursor = 0;
    auto next = [&]() {
      if (cursor == tokens.size()) throw std::runtime_error("short EOS table");
      return tokens[cursor++];
    };
    nvar_ = std::stoi(next());
    nx2_ = std::stoi(next());
    nrho_ = std::stoi(next());
    x2_min_ = std::stod(next());
    x2_max_ = std::stod(next());
    rho_min_ = std::stod(next());
    rho_max_ = std::stod(next());
    if (nvar_ < 7 || nx2_ < 2 || nrho_ < 2) {
      throw std::runtime_error("EOS table lacks the seven-field schema");
    }
    ratios_.resize(nvar_);
    for (double& value : ratios_) value = std::stod(next());
    data_.resize(static_cast<std::size_t>(nvar_)*nx2_*nrho_);
    for (double& value : data_) value = std::stod(next());
    if (cursor != tokens.size()) throw std::runtime_error("long EOS table");
  }

  MaterialState FromRhoTemperature(double rho, double temperature) const {
    const double logrho = std::log10(rho);
    if (logrho < rho_min_ || logrho > rho_max_ || !(temperature > 0.0)) {
      return Invalid();
    }
    const double target = std::log10(temperature);
    double lower = x2_min_, upper = x2_max_;
    const double lower_t = Interpolate(3, lower, logrho);
    const double upper_t = Interpolate(3, upper, logrho);
    if (target < lower_t || target > upper_t) return Invalid();
    for (int iteration = 0; iteration < 64; ++iteration) {
      const double middle = 0.5*(lower+upper);
      if (Interpolate(3, middle, logrho) < target) lower = middle;
      else upper = middle;
    }
    const double temperature_coordinate = 0.5*(lower+upper);
    const double logu = temperature_coordinate-std::log10(ratios_[3]);
    const double energy_density = rho*std::pow(10.0, logu);
    const double pressure_coordinate = logu+std::log10(ratios_[0]);
    const double entropy_coordinate = logu+std::log10(ratios_[4]);
    const double nabla_coordinate = logu+std::log10(ratios_[6]);
    if (!InX2(pressure_coordinate) || !InX2(entropy_coordinate)
        || !InX2(nabla_coordinate)) return Invalid();
    return {
      energy_density*std::pow(
          10.0, Interpolate(0, pressure_coordinate, logrho)),
      energy_density,
      temperature,
      std::pow(10.0, Interpolate(4, entropy_coordinate, logrho)),
      std::pow(10.0, Interpolate(6, nabla_coordinate, logrho))
    };
  }

  MaterialState FromRhoTotalPressure(double rho, double total_pressure) const {
    auto residual = [&](double log_temperature) {
      const double temperature = std::pow(10.0, log_temperature);
      const MaterialState state = FromRhoTemperature(rho, temperature);
      if (!std::isfinite(state.pressure)) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      return state.pressure+kRadiationConstant*std::pow(temperature, 4)/3.0
          -total_pressure;
    };
    double previous_t = 0.0;
    double previous_f = std::numeric_limits<double>::quiet_NaN();
    double lower = 0.0, upper = 0.0;
    for (int sample = 0; sample < 320 && upper == 0.0; ++sample) {
      const double log_temperature = 2.5+(7.0-2.5)*sample/319.0;
      const double value = residual(log_temperature);
      if (std::isfinite(previous_f) && std::isfinite(value)
          && previous_f <= 0.0 && value >= 0.0) {
        lower = previous_t;
        upper = log_temperature;
      }
      previous_t = log_temperature;
      previous_f = value;
    }
    if (!(upper > lower)) return Invalid();
    for (int iteration = 0; iteration < 64; ++iteration) {
      const double middle = 0.5*(lower+upper);
      if (residual(middle) < 0.0) lower = middle;
      else upper = middle;
    }
    return FromRhoTemperature(rho, std::pow(10.0, 0.5*(lower+upper)));
  }

  AdiabaticDerivatives MixtureAdiabaticDerivatives(
      double rho, double temperature) const {
    const MaterialState center = FromRhoTemperature(rho, temperature);
    if (!std::isfinite(center.entropy)) return {NAN, NAN};
    const double target_entropy = center.entropy
        +4.0*kRadiationConstant*std::pow(temperature, 3)/(3.0*rho);
    auto temperature_on_adiabat = [&](double trial_rho) {
      auto residual = [&](double log_temperature) {
        const double trial_t = std::pow(10.0, log_temperature);
        const MaterialState state = FromRhoTemperature(trial_rho, trial_t);
        return state.entropy
            +4.0*kRadiationConstant*std::pow(trial_t, 3)/(3.0*trial_rho)
            -target_entropy;
      };
      // Different fields use shifted x2 coordinates, so not every
      // temperature covered by the temperature field is simultaneously in
      // range for pressure and entropy.  Scan for a finite sign-changing
      // bracket instead of assuming the nominal temperature endpoints work.
      double lower = 0.0, upper = 0.0;
      double previous_t = 0.0;
      double previous_f = std::numeric_limits<double>::quiet_NaN();
      for (int sample = 0; sample < 320 && upper == 0.0; ++sample) {
        const double log_temperature = 2.5+(7.0-2.5)*sample/319.0;
        const double value = residual(log_temperature);
        if (std::isfinite(previous_f) && std::isfinite(value)
            && previous_f <= 0.0 && value >= 0.0) {
          lower = previous_t;
          upper = log_temperature;
        }
        if (std::isfinite(value)) {
          previous_t = log_temperature;
          previous_f = value;
        }
      }
      if (!(upper > lower)) return std::numeric_limits<double>::quiet_NaN();
      for (int iteration = 0; iteration < 64; ++iteration) {
        const double middle = 0.5*(lower+upper);
        if (residual(middle) < 0.0) lower = middle;
        else upper = middle;
      }
      return std::pow(10.0, 0.5*(lower+upper));
    };
    constexpr double epsilon = 1.0e-4;
    const double rho_minus = rho*std::exp(-epsilon);
    const double rho_plus = rho*std::exp(epsilon);
    const double t_minus = temperature_on_adiabat(rho_minus);
    const double t_plus = temperature_on_adiabat(rho_plus);
    const MaterialState minus = FromRhoTemperature(rho_minus, t_minus);
    const MaterialState plus = FromRhoTemperature(rho_plus, t_plus);
    const double p_minus = minus.pressure
        +kRadiationConstant*std::pow(t_minus, 4)/3.0;
    const double p_plus = plus.pressure
        +kRadiationConstant*std::pow(t_plus, 4)/3.0;
    if (!(t_minus > 0.0) || !(t_plus > 0.0)
        || !(p_minus > 0.0) || !(p_plus > 0.0)) return {NAN, NAN};
    const double dlnp = std::log(p_plus/p_minus);
    return {std::log(t_plus/t_minus)/dlnp,
            std::log(rho_plus/rho_minus)/dlnp > 0.0
                ? dlnp/std::log(rho_plus/rho_minus) : NAN};
  }

 private:
  static MaterialState Invalid() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan, nan, nan, nan};
  }
  bool InX2(double value) const {
    return value >= x2_min_ && value <= x2_max_;
  }
  double Interpolate(int variable, double x2, double logrho) const {
    double x = (x2-x2_min_)*(nx2_-1)/(x2_max_-x2_min_);
    double y = (logrho-rho_min_)*(nrho_-1)/(rho_max_-rho_min_);
    int ix = std::clamp(static_cast<int>(x), 0, nx2_-2);
    int iy = std::clamp(static_cast<int>(y), 0, nrho_-2);
    const double fx = x-ix, fy = y-iy;
    auto value = [&](int j, int i) {
      return data_[(static_cast<std::size_t>(variable)*nx2_+j)*nrho_+i];
    };
    return (1.0-fx)*((1.0-fy)*value(ix,iy)+fy*value(ix,iy+1))
        +fx*((1.0-fy)*value(ix+1,iy)+fy*value(ix+1,iy+1));
  }

  int nvar_ = 0, nx2_ = 0, nrho_ = 0;
  double x2_min_ = 0.0, x2_max_ = 0.0, rho_min_ = 0.0, rho_max_ = 0.0;
  std::vector<double> ratios_, data_;
};

struct ProfileRow {
  double radius;
  double mu;
  double density;
  double pressure;
};

std::vector<std::string> Split(const std::string& line, char separator) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, separator)) fields.push_back(field);
  return fields;
}

std::vector<ProfileRow> LoadProfile(const std::string& path, double target_mu) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open profile " + path);
  std::string line;
  std::getline(input, line);
  const std::vector<std::string> names = Split(line, ',');
  std::map<std::string, std::size_t> column;
  for (std::size_t index = 0; index < names.size(); ++index) {
    column[names[index]] = index;
  }
  std::vector<ProfileRow> all;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') continue;
    const std::vector<std::string> fields = Split(line, ',');
    all.push_back({std::stod(fields[column["radius_cm"]]),
                   std::stod(fields[column["mu"]]),
                   std::stod(fields[column["density_g_cm3"]]),
                   std::stod(fields[column["pressure_dyn_cm2"]])});
  }
  double selected_mu = all.front().mu;
  for (const ProfileRow& row : all) {
    if (std::abs(row.mu-target_mu) < std::abs(selected_mu-target_mu)) {
      selected_mu = row.mu;
    }
  }
  std::vector<ProfileRow> ray;
  for (const ProfileRow& row : all) {
    if (row.mu == selected_mu) ray.push_back(row);
  }
  return ray;
}

struct AuditRow {
  ProfileRow profile;
  MaterialState material;
  double radiation_pressure_fraction;
  double mixture_nabla_ad;
  double mixture_gamma1;
  double profile_nabla;
  double gamma_profile;
  double effective_gravity;
  double brunt_vaisala_frequency_squared;
};

std::vector<AuditRow> Audit(const EosTable& eos,
                            const std::vector<ProfileRow>& profile) {
  std::vector<AuditRow> rows;
  for (const ProfileRow& row : profile) {
    const MaterialState state = eos.FromRhoTotalPressure(
        row.density, row.pressure);
    if (!std::isfinite(state.temperature)) continue;
    const double radiation_pressure = kRadiationConstant
        *std::pow(state.temperature, 4)/3.0;
    const AdiabaticDerivatives adiabatic = eos.MixtureAdiabaticDerivatives(
        row.density, state.temperature);
    rows.push_back({row, state, radiation_pressure/row.pressure,
                    adiabatic.nabla, adiabatic.gamma1,
                    NAN, NAN, NAN, NAN});
  }
  for (std::size_t index = 1; index+1 < rows.size(); ++index) {
    const AuditRow& lower = rows[index-1];
    const AuditRow& upper = rows[index+1];
    const double dlnp = std::log(upper.profile.pressure/lower.profile.pressure);
    const double dr = upper.profile.radius-lower.profile.radius;
    rows[index].profile_nabla =
        std::log(upper.material.temperature/lower.material.temperature)/dlnp;
    rows[index].gamma_profile = dlnp
        /std::log(upper.profile.density/lower.profile.density);
    const double dpdr = (upper.profile.pressure-lower.profile.pressure)/dr;
    rows[index].effective_gravity = -dpdr/rows[index].profile.density;
    const double dlnpdr = dlnp/dr;
    const double dlnrhodr = std::log(
        upper.profile.density/lower.profile.density)/dr;
    rows[index].brunt_vaisala_frequency_squared =
        rows[index].effective_gravity
        *(dlnpdr/rows[index].mixture_gamma1-dlnrhodr);
  }
  return rows;
}

void Write(const std::vector<AuditRow>& rows, const std::string& path) {
  std::ofstream output(path);
  if (!output) throw std::runtime_error("cannot write " + path);
  output << "radius_cm,mu,density_g_cm3,total_pressure_dyn_cm2,"
      "temperature_k,material_pressure_dyn_cm2,radiation_pressure_fraction,"
      "material_entropy_cgs,material_nabla_ad,mixture_nabla_ad,"
      "mixture_gamma1,profile_nabla,gamma_profile,superadiabaticity,"
      "effective_gravity_cm_s2,brunt_vaisala_frequency_squared_s-2,"
      "convective_growth_time_s,convective_growth_time_over_tdyn,"
      "pressure_scale_height_cm\n"
      << std::scientific << std::setprecision(12);
  for (const AuditRow& row : rows) {
    output << row.profile.radius << ',' << row.profile.mu << ','
        << row.profile.density << ',' << row.profile.pressure << ','
        << row.material.temperature << ',' << row.material.pressure << ','
        << row.radiation_pressure_fraction << ',' << row.material.entropy << ','
        << row.material.nabla_ad << ',' << row.mixture_nabla_ad << ','
        << row.mixture_gamma1 << ',' << row.profile_nabla << ','
        << row.gamma_profile << ','
        << row.profile_nabla-row.mixture_nabla_ad << ','
        << row.effective_gravity << ','
        << row.brunt_vaisala_frequency_squared << ',';
    const double growth_time = row.brunt_vaisala_frequency_squared < 0.0
        ? 1.0/std::sqrt(-row.brunt_vaisala_frequency_squared) : NAN;
    const double pressure_scale_height = row.effective_gravity > 0.0
        ? row.profile.pressure/(row.profile.density*row.effective_gravity) : NAN;
    output << growth_time << ',' << growth_time/kDynamicalTimeSeconds << ','
           << pressure_scale_height << '\n';
  }
}

void Summarize(const std::vector<AuditRow>& rows, const std::string& name) {
  double maximum = -std::numeric_limits<double>::infinity();
  double minimum = std::numeric_limits<double>::infinity();
  double minimum_growth_time = std::numeric_limits<double>::infinity();
  double minimum_growth_radius = NAN;
  double unstable_inner = NAN, unstable_outer = NAN;
  std::size_t valid = 0, unstable = 0;
  for (const AuditRow& row : rows) {
    const double excess = row.profile_nabla-row.mixture_nabla_ad;
    if (!std::isfinite(excess)) continue;
    ++valid;
    maximum = std::max(maximum, excess);
    minimum = std::min(minimum, excess);
    if (excess > 0.0) {
      ++unstable;
      if (!std::isfinite(unstable_inner)) unstable_inner = row.profile.radius;
      unstable_outer = row.profile.radius;
    }
    if (row.brunt_vaisala_frequency_squared < 0.0) {
      const double growth_time = 1.0/std::sqrt(
          -row.brunt_vaisala_frequency_squared);
      if (growth_time < minimum_growth_time) {
        minimum_growth_time = growth_time;
        minimum_growth_radius = row.profile.radius;
      }
    }
  }
  std::cout << name << " samples=" << rows.size() << " valid_gradient="
      << valid << " unstable_fraction="
      << (valid ? static_cast<double>(unstable)/valid : NAN)
      << " superadiabaticity_min=" << minimum
      << " superadiabaticity_max=" << maximum
      << " unstable_inner_cm=" << unstable_inner
      << " unstable_outer_cm=" << unstable_outer
      << " minimum_convective_growth_time_s=" << minimum_growth_time
      << " minimum_convective_growth_time_over_tdyn="
      << minimum_growth_time/kDynamicalTimeSeconds
      << " minimum_growth_radius_cm=" << minimum_growth_radius << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: " << argv[0]
        << " EOS.tab PROFILE.csv EQUATOR.csv POLAR.csv\n";
    return EXIT_FAILURE;
  }
  try {
    const EosTable eos(argv[1]);
    const std::vector<AuditRow> equator = Audit(eos, LoadProfile(argv[2], 0.0));
    const std::vector<AuditRow> polar = Audit(eos, LoadProfile(argv[2], 1.0));
    Write(equator, argv[3]);
    Write(polar, argv[4]);
    std::cout << std::scientific << std::setprecision(8);
    Summarize(equator, "equator");
    Summarize(polar, "polar");
  } catch (const std::exception& error) {
    std::cerr << "audit_initial_stratification: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
