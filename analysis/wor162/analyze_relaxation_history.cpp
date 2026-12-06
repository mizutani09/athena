#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kDay = 86400.0;
constexpr double kDynamicalTime = 1.03413107e7;
constexpr double kGravitationalConstant = 6.67430e-8;
constexpr double kCodeTimeSeconds = 2.19999657e4;
constexpr double kMinimumStabilityAssessmentDurationTdyn = 3.0;
// History output and target times are decimal text.  A run aimed exactly at
// three dynamical times can therefore round a few parts in 1e10 below the
// mathematical target.  This tolerance is far below one hydrodynamic step.
constexpr double kDurationToleranceTdyn = 1.0e-8;

struct History {
  std::vector<std::string> names;
  std::vector<std::vector<double> > rows;
};

void ParseHeader(const std::string& line, std::vector<std::string>* names) {
  if (line.compare(0, 2, "# ") != 0 ||
      line.find("[1]=") == std::string::npos) return;
  std::stringstream fields(line.substr(2));
  std::string field;
  while (fields >> field) {
    const std::size_t equal = field.find('=');
    if (equal != std::string::npos) names->push_back(field.substr(equal+1));
  }
}

std::vector<std::string> ReadHeader(const std::string& filename) {
  std::ifstream input(filename.c_str());
  if (!input) throw std::runtime_error("cannot open history header source " + filename);
  std::vector<std::string> names;
  std::string line;
  while (std::getline(input, line)) ParseHeader(line, &names);
  if (names.empty()) {
    throw std::runtime_error("history header source has no column header");
  }
  return names;
}

History ReadHistory(const std::string& filename,
                    const std::string& header_filename) {
  std::ifstream input(filename.c_str());
  if (!input) throw std::runtime_error("cannot open " + filename);
  History history;
  std::string line;
  while (std::getline(input, line)) {
    if (line.compare(0, 2, "# ") == 0) {
      ParseHeader(line, &history.names);
    } else if (!line.empty() && line[0] != '#') {
      std::stringstream values(line);
      std::vector<double> row;
      double value = 0.0;
      while (values >> value) row.push_back(value);
      if (!row.empty()) {
        if (!history.rows.empty() && row.front() == history.rows.back().front()) {
          history.rows.back() = row;
        } else {
          history.rows.push_back(row);
        }
      }
    }
  }
  if (history.names.empty() && !header_filename.empty()) {
    history.names = ReadHeader(header_filename);
  }
  if (history.names.empty() || history.rows.empty()) {
    throw std::runtime_error("history file has no header or data");
  }
  // Athena++ restart histories contain data only.  A binary may append the
  // two localized force-balance columns introduced after the restart's
  // original header was written, so extend an external legacy header when
  // the row width identifies exactly that schema change.
  if (!header_filename.empty()
      && (history.rows.front().size() == history.names.size()+2
          || history.rows.front().size() == history.names.size()+12)) {
    history.names.push_back("core_region_full_force_error2");
    history.names.push_back("core_region_full_force_norm2");
  }
  if (!header_filename.empty()
      && history.rows.front().size() == history.names.size()+10) {
    const char* transport[] = {
      "boundary_radiative_luminosity_erg_s",
      "shell400_radiative_luminosity_erg_s", "shell400_gas_enthalpy_luminosity_erg_s",
      "shell400_mass_flux_g_s",
      "shell800_radiative_luminosity_erg_s", "shell800_gas_enthalpy_luminosity_erg_s",
      "shell800_mass_flux_g_s",
      "shell1100_radiative_luminosity_erg_s", "shell1100_gas_enthalpy_luminosity_erg_s",
      "shell1100_mass_flux_g_s"};
    for (const char* name : transport) history.names.push_back(name);
  }
  for (const std::vector<double>& row : history.rows) {
    if (row.size() != history.names.size()) {
      throw std::runtime_error("history row width does not match header");
    }
    for (const double value : row) {
      if (!std::isfinite(value)) {
        throw std::runtime_error("history contains a non-finite value");
      }
    }
  }
  return history;
}

std::size_t Column(const History& history, const std::string& name) {
  for (std::size_t i = 0; i < history.names.size(); ++i) {
    if (history.names[i] == name) return i;
  }
  throw std::runtime_error("missing history column: " + name);
}

std::size_t OptionalColumn(const History& history, const std::string& name) {
  for (std::size_t i = 0; i < history.names.size(); ++i) {
    if (history.names[i] == name) return i;
  }
  return history.names.size();
}

double Relative(double value, double reference) {
  return (value-reference)/reference;
}

double NormRatio(double error_squared, double norm_squared) {
  return norm_squared > 0.0
      ? std::sqrt(std::max(0.0, error_squared/norm_squared)) : 0.0;
}

struct WindowStats {
  std::size_t samples = 0;
  double mean = 0.0;
  double fractional_standard_deviation = 0.0;
  double relative_slope_per_window = 0.0;
};

WindowStats SummarizeWindow(const std::vector<double>& times,
                            const std::vector<double>& values,
                            double start_time, double window_width) {
  if (times.size() != values.size() || times.empty() || !(window_width > 0.0)) {
    throw std::invalid_argument("invalid late-time window");
  }
  const auto begin = std::lower_bound(times.begin(), times.end(), start_time);
  const std::size_t first = static_cast<std::size_t>(begin-times.begin());
  WindowStats result;
  result.samples = times.size()-first;
  if (result.samples == 0) return result;
  double mean_time = 0.0;
  for (std::size_t i = first; i < times.size(); ++i) {
    mean_time += times[i]/result.samples;
    result.mean += values[i]/result.samples;
  }
  double variance = 0.0;
  double time_variance = 0.0;
  double covariance = 0.0;
  for (std::size_t i = first; i < times.size(); ++i) {
    const double dt = times[i]-mean_time;
    const double dv = values[i]-result.mean;
    variance += dv*dv/result.samples;
    time_variance += dt*dt;
    covariance += dt*dv;
  }
  const double normalization = std::abs(result.mean);
  result.fractional_standard_deviation = normalization > 0.0
      ? std::sqrt(variance)/normalization : 0.0;
  result.relative_slope_per_window = normalization > 0.0
      && time_variance > 0.0
      ? covariance/time_variance*window_width/normalization : 0.0;
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 4 || argc > 7) {
      std::cerr << "usage: " << argv[0]
                << " INPUT.hst OUTPUT.csv SUMMARY.json [TDYN_SECONDS]"
                   " [HEADER.hst] [LATE_WINDOW_TDYN]\n";
      return 2;
    }
    const double dynamical_time = argc >= 5
        ? std::stod(argv[4]) : kDynamicalTime;
    if (!(dynamical_time > 0.0)) {
      throw std::invalid_argument("dynamical time must be positive");
    }
    const double late_window_tdyn = argc >= 7 ? std::stod(argv[6]) : 1.0;
    if (!(late_window_tdyn > 0.0) || !std::isfinite(late_window_tdyn))
      throw std::invalid_argument("late window must be finite and positive");
    const History h = ReadHistory(argv[1], argc >= 6 ? argv[5] : "");
    const std::size_t time = Column(h, "time");
    const std::size_t mass = Column(h, "mapped_stellar_mass_g");
    const std::size_t angular_momentum = Column(h, "mapped_Jz_g_cm2_s");
    const std::size_t hydro_energy = Column(h, "mapped_E_erg");
    const std::size_t radiation_energy = OptionalColumn(h, "radiation_energy_erg");
    const std::size_t gas_internal_energy = OptionalColumn(
        h, "gas_internal_energy_erg");
    const std::size_t self_energy = Column(h, "self_potential_energy_erg");
    const std::size_t core_energy = Column(h, "core_potential_energy_erg");
    const std::size_t radial_momentum = Column(
        h, "stellar_radial_momentum_g_cm_s");
    const std::size_t radial_ke = Column(h, "stellar_radial_ke_erg");
    const std::size_t nonradial_ke = Column(h, "stellar_nonradial_perturbation_ke_erg");
    const std::size_t mach2_mass = Column(h, "stellar_radial_mach2_mass_g");
    const std::size_t mach_max = Column(h, "stellar_radial_mach_max");
    const std::size_t r_mass = Column(h, "stellar_r_mass_g_cm");
    const std::size_t r2_mass = Column(h, "stellar_r2_mass_g_cm2");
    const std::size_t pressure_virial = Column(h, "stellar_pressure_virial_erg");
    const std::size_t self_virial = Column(h, "stellar_self_gravity_virial_erg");
    const std::size_t core_virial = Column(h, "stellar_core_gravity_virial_erg");
    const std::size_t kinetic = Column(h, "stellar_kinetic_energy_erg");
    const std::size_t outside_mass = Column(h, "stellar_mass_outside_initial_surface_g");
    const std::size_t q_mass = Column(h, "stellar_ellipsoidal_radius_mass_g");
    const std::size_t q_max = Column(h, "stellar_ellipsoidal_radius_max");
    const std::size_t mach_max_interior = OptionalColumn(
        h, "stellar_radial_mach_max_interior");
    const std::size_t mach_max_surface_taper = OptionalColumn(
        h, "stellar_radial_mach_max_surface_taper");
    const std::size_t mach_max_dense = OptionalColumn(
        h, "stellar_radial_mach_max_rho_ge_surface");
    const std::size_t mach_max_thin = OptionalColumn(
        h, "stellar_radial_mach_max_rho_lt_surface");
    const std::size_t mach_gt_0p1_mass = OptionalColumn(
        h, "stellar_mass_radial_mach_gt_0p1_g");
    const std::size_t mach_gt_0p1_r_mass = OptionalColumn(
        h, "stellar_r_mass_radial_mach_gt_0p1_g_cm");
    const std::size_t mach_gt_0p1_logrho_mass = OptionalColumn(
        h, "stellar_logrho_mass_radial_mach_gt_0p1_g");
    const std::size_t mach_gt_0p3_mass = OptionalColumn(
        h, "stellar_mass_radial_mach_gt_0p3_g");
    const std::size_t wenoz_cells = OptionalColumn(h, "wenoz_available_cells");
    const std::size_t wenoz_sensor = OptionalColumn(h, "wenoz_sensor_fallback_cells");
    const std::size_t wenoz_amr = OptionalColumn(h, "wenoz_amr_fallback_cells");
    const std::size_t wenoz_fallback = OptionalColumn(h, "wenoz_plm_fallback_cells");
    const std::size_t wenoz_fallback_mass = OptionalColumn(
        h, "wenoz_plm_fallback_stellar_mass_g");
    const std::size_t relaxation_inertial_delta = OptionalColumn(
        h, "relaxation_inertial_ke_delta_erg");
    const std::size_t relaxation_inertial_power = OptionalColumn(
        h, "relaxation_inertial_power_erg_s");
    const std::size_t relaxation_corot_removed = OptionalColumn(
        h, "relaxation_corot_ke_removed_erg");
    const std::size_t relaxation_corot_power = OptionalColumn(
        h, "relaxation_corot_power_erg_s");
    const std::size_t core_luminosity = OptionalColumn(
        h, "core_luminosity_injected_erg_s");
    const std::size_t boundary_luminosity = OptionalColumn(
        h, "boundary_radiative_luminosity_erg_s");
    const std::size_t material_force_error = OptionalColumn(h, "force_error2");
    const std::size_t material_force_norm = OptionalColumn(h, "force_norm2");
    const std::size_t full_force_error = OptionalColumn(h, "full_force_error2");
    const std::size_t full_force_norm = OptionalColumn(h, "full_force_norm2");
    const std::size_t core_full_force_error = OptionalColumn(
        h, "core_region_full_force_error2");
    const std::size_t core_full_force_norm = OptionalColumn(
        h, "core_region_full_force_norm2");
    std::vector<std::size_t> meshblocks;
    for (int level = 0; level < 32; ++level) {
      const std::size_t column = OptionalColumn(
          h, "meshblocks_L"+std::to_string(level));
      if (column == h.names.size()) break;
      meshblocks.push_back(column);
    }
    const bool has_wenoz = wenoz_cells < h.names.size()
        && wenoz_fallback < h.names.size();
    const bool has_surface_mach = mach_max_interior < h.names.size()
        && mach_max_surface_taper < h.names.size()
        && mach_max_dense < h.names.size() && mach_max_thin < h.names.size()
        && mach_gt_0p1_mass < h.names.size()
        && mach_gt_0p1_r_mass < h.names.size()
        && mach_gt_0p1_logrho_mass < h.names.size()
        && mach_gt_0p3_mass < h.names.size();
    const bool has_relaxation = relaxation_inertial_delta < h.names.size()
        && relaxation_inertial_power < h.names.size()
        && relaxation_corot_removed < h.names.size()
        && relaxation_corot_power < h.names.size();
    const bool has_core_luminosity = core_luminosity < h.names.size();
    const bool has_meshblocks = !meshblocks.empty();
    const bool has_material_force = material_force_error < h.names.size()
        && material_force_norm < h.names.size();
    const bool has_full_force = full_force_error < h.names.size()
        && full_force_norm < h.names.size();
    const bool has_core_full_force = core_full_force_error < h.names.size()
        && core_full_force_norm < h.names.size();

    const std::vector<double>& initial = h.rows.front();
    const double initial_mechanical = initial[hydro_energy]+initial[self_energy]
        +initial[core_energy];
    const bool has_radiation_energy = radiation_energy < h.names.size();
    const bool has_gas_internal_energy = gas_internal_energy < h.names.size();
    const double initial_radiation = has_radiation_energy
        ? initial[radiation_energy] : 0.0;
    const double initial_total_with_radiation = initial_mechanical+initial_radiation;
    const double initial_abs_gravitational_energy = std::abs(
        initial[self_virial]+initial[core_virial]);
    const double initial_mean_radius = initial[r_mass]/initial[mass];
    const double initial_rms_radius = std::sqrt(initial[r2_mass]/initial[mass]);
    const double initial_breakup_angular_momentum = initial[mass]*std::sqrt(
        kGravitationalConstant*initial[mass]*initial_mean_radius);
    const double initial_angular_momentum_breakup_fraction =
        std::abs(initial[angular_momentum])/initial_breakup_angular_momentum;
    const bool initial_has_significant_angular_momentum =
        initial_angular_momentum_breakup_fraction > 1.0e-4;
    std::ofstream csv(argv[2]);
    if (!csv) throw std::runtime_error("cannot create CSV output");
    csv << "time_code,time_days,time_over_tdyn,mass_relative_drift,J_relative_drift,"
           "angular_momentum_g_cm2_s,angular_momentum_breakup_fraction,"
           "mechanical_energy_relative_drift,"
           "total_energy_with_radiation_relative_drift,"
           "total_energy_delta_over_abs_W,"
           "source_adjusted_total_energy_delta_over_abs_W,"
           "radiation_energy_erg,"
           "gas_internal_energy_erg,radiation_to_gas_internal_energy,"
           "radial_mach_rms,radial_mach_max,"
           "radial_ke_over_abs_W,coherent_radial_ke_over_radial_ke,"
           "nonradial_perturbation_ke_over_abs_W,"
           "mean_radius_cm,rms_radius_cm,virial_relative_residual,"
           "outside_initial_surface_mass_fraction,mean_ellipsoidal_radius,"
           "max_ellipsoidal_radius,radial_mach_max_interior,"
           "radial_mach_max_surface_taper,radial_mach_max_rho_ge_surface,"
           "radial_mach_max_rho_lt_surface,radial_mach_gt_0p1_mass_fraction,"
           "radial_mach_gt_0p1_mean_radius_cm,"
           "radial_mach_gt_0p1_geometric_mean_density_g_cm3,"
           "radial_mach_gt_0p3_mass_fraction,wenoz_available_cells,"
           "wenoz_sensor_fallback_cells,wenoz_amr_fallback_cells,"
           "wenoz_plm_fallback_cells,wenoz_sensor_fallback_fraction,"
           "wenoz_amr_fallback_fraction,wenoz_plm_fallback_fraction,"
           "wenoz_plm_fallback_stellar_mass_fraction,"
           "material_force_l2_relative,full_force_l2_relative,"
           "core_region_full_force_l2_relative";
    for (std::size_t level = 0; level < meshblocks.size(); ++level) {
      csv << ",meshblocks_L" << level;
    }
    csv << ",meshblocks_total,relaxation_inertial_ke_delta_erg,"
           "relaxation_inertial_power_erg_s,"
           "relaxation_corot_ke_removed_erg,"
           "relaxation_corot_power_erg_s\n";
    csv << std::scientific << std::setprecision(12);

    double maximum_mass_drift = 0.0;
    double maximum_j_drift = 0.0;
    double maximum_angular_momentum_breakup_fraction = 0.0;
    double maximum_energy_drift = 0.0;
    double maximum_total_with_radiation_drift = 0.0;
    double maximum_mach_rms = 0.0;
    double maximum_mach = 0.0;
    double maximum_mach_interior = 0.0;
    double maximum_mach_surface_taper = 0.0;
    double maximum_mach_dense = 0.0;
    double maximum_mach_thin = 0.0;
    double maximum_mach_gt_0p1_mass_fraction = 0.0;
    double maximum_mach_gt_0p3_mass_fraction = 0.0;
    double maximum_virial = 0.0;
    double maximum_radial_ke_fraction = 0.0;
    double maximum_coherent_radial_ke_fraction = 0.0;
    double maximum_nonradial_ke_fraction = 0.0;
    double maximum_mean_radius_drift = 0.0;
    double maximum_rms_radius_drift = 0.0;
    double maximum_wenoz_sensor_fraction = 0.0;
    double maximum_wenoz_amr_fraction = 0.0;
    double maximum_wenoz_fallback_fraction = 0.0;
    double maximum_wenoz_fallback_mass_fraction = 0.0;
    double maximum_meshblocks = 0.0;
    double cumulative_relaxation_inertial_work = 0.0;
    double budget_relaxation_inertial_work = 0.0;
    double cumulative_relaxation_corot_removed = 0.0;
    double cumulative_core_luminosity_injected = 0.0;
    double cumulative_boundary_radiation_escaped = 0.0;
    double maximum_abs_relaxation_inertial_power = 0.0;
    double maximum_relaxation_corot_power = 0.0;
    double maximum_material_force_l2 = 0.0;
    double maximum_full_force_l2 = 0.0;
    double maximum_core_full_force_l2 = 0.0;
    std::vector<double> sample_times;
    std::vector<double> radial_ke_series;
    std::vector<double> nonradial_ke_series;
    std::vector<double> total_perturbation_ke_series;
    std::vector<double> mach_rms_series;
    std::vector<double> mean_radius_series;
    std::vector<double> full_force_series;
    sample_times.reserve(h.rows.size());
    radial_ke_series.reserve(h.rows.size());
    nonradial_ke_series.reserve(h.rows.size());
    total_perturbation_ke_series.reserve(h.rows.size());
    mach_rms_series.reserve(h.rows.size());
    mean_radius_series.reserve(h.rows.size());
    full_force_series.reserve(h.rows.size());
    for (std::size_t row_index = 0; row_index < h.rows.size(); ++row_index) {
      const std::vector<double>& row = h.rows[row_index];
      if (boundary_luminosity < h.names.size() && row_index > 0) {
        const auto& previous = h.rows[row_index-1];
        cumulative_boundary_radiation_escaped += 0.5*kCodeTimeSeconds
            *(row[time]-previous[time])
            *(row[boundary_luminosity]+previous[boundary_luminosity]);
      }
      if (has_core_luminosity && row_index > 0) {
        const std::vector<double>& previous = h.rows[row_index-1];
        const double interval_seconds =
            (row[time]-previous[time])*kCodeTimeSeconds;
        cumulative_core_luminosity_injected += 0.5*interval_seconds
            *(row[core_luminosity]+previous[core_luminosity]);
      }
      const double mechanical = row[hydro_energy]+row[self_energy]+row[core_energy];
      const double mass_drift = Relative(row[mass], initial[mass]);
      const double j_drift = initial_has_significant_angular_momentum
          ? Relative(row[angular_momentum], initial[angular_momentum]) : 0.0;
      const double energy_drift = Relative(mechanical, initial_mechanical);
      const double radiation = has_radiation_energy ? row[radiation_energy] : 0.0;
      const double gas_internal = has_gas_internal_energy
          ? row[gas_internal_energy] : 0.0;
      const double total_with_radiation_drift = Relative(
          mechanical+radiation, initial_total_with_radiation);
      const double mach_rms = std::sqrt(std::max(0.0, row[mach2_mass]/row[mass]));
      const double gravity_virial = row[self_virial]+row[core_virial];
      const double virial = (2.0*row[kinetic]+row[pressure_virial]+gravity_virial)
          /std::abs(gravity_virial);
      const double binding = std::abs(gravity_virial);
      const double radial_ke_fraction = row[radial_ke]/binding;
      const double coherent_radial_ke = row[radial_momentum]*row[radial_momentum]
          /(2.0*row[mass]);
      const double coherent_radial_ke_fraction = row[radial_ke] > 0.0
          ? coherent_radial_ke/row[radial_ke] : 0.0;
      const double nonradial_ke_fraction = row[nonradial_ke]/binding;
      const double mean_radius = row[r_mass]/row[mass];
      const double rms_radius = std::sqrt(row[r2_mass]/row[mass]);
      const double breakup_angular_momentum = row[mass]*std::sqrt(
          kGravitationalConstant*row[mass]*mean_radius);
      const double angular_momentum_breakup_fraction =
          breakup_angular_momentum > 0.0
          ? std::abs(row[angular_momentum])/breakup_angular_momentum : 0.0;
      const double mean_radius_drift = Relative(mean_radius, initial_mean_radius);
      const double rms_radius_drift = Relative(rms_radius, initial_rms_radius);
      const double available_cells = has_wenoz ? row[wenoz_cells] : 0.0;
      const double sensor_cells = has_wenoz && wenoz_sensor < h.names.size()
          ? row[wenoz_sensor] : 0.0;
      const double amr_cells = has_wenoz && wenoz_amr < h.names.size()
          ? row[wenoz_amr] : 0.0;
      const double fallback_cells = has_wenoz ? row[wenoz_fallback] : 0.0;
      const double fallback_fraction = available_cells > 0.0
          ? fallback_cells/available_cells : 0.0;
      const double fallback_mass_fraction = has_wenoz
          && wenoz_fallback_mass < h.names.size() && row[mass] > 0.0
          ? row[wenoz_fallback_mass]/row[mass] : 0.0;
      const double surface_mach_interior = has_surface_mach
          ? row[mach_max_interior] : 0.0;
      const double surface_mach_taper = has_surface_mach
          ? row[mach_max_surface_taper] : 0.0;
      const double surface_mach_dense = has_surface_mach
          ? row[mach_max_dense] : 0.0;
      const double surface_mach_thin = has_surface_mach
          ? row[mach_max_thin] : 0.0;
      const double high_mach_mass = has_surface_mach
          ? row[mach_gt_0p1_mass] : 0.0;
      const double high_mach_mass_fraction = row[mass] > 0.0
          ? high_mach_mass/row[mass] : 0.0;
      const double high_mach_mean_radius = high_mach_mass > 0.0
          ? row[mach_gt_0p1_r_mass]/high_mach_mass : 0.0;
      const double high_mach_mean_density = high_mach_mass > 0.0
          ? std::exp(row[mach_gt_0p1_logrho_mass]/high_mach_mass) : 0.0;
      const double very_high_mach_mass_fraction = has_surface_mach
          && row[mass] > 0.0 ? row[mach_gt_0p3_mass]/row[mass] : 0.0;
      double meshblock_total = 0.0;
      if (has_meshblocks) {
        for (const std::size_t column : meshblocks) meshblock_total += row[column];
      }
      const double relaxation_delta = has_relaxation
          ? row[relaxation_inertial_delta] : 0.0;
      const double relaxation_power = has_relaxation
          ? row[relaxation_inertial_power] : 0.0;
      const double corot_removed = has_relaxation
          ? row[relaxation_corot_removed] : 0.0;
      const double corot_power = has_relaxation
          ? row[relaxation_corot_power] : 0.0;
      cumulative_relaxation_inertial_work += relaxation_delta;
      cumulative_relaxation_corot_removed += corot_removed;
      if (row_index > 0) budget_relaxation_inertial_work += relaxation_delta;
      const double total_energy_delta =
          mechanical+radiation-initial_total_with_radiation;
      const double total_energy_delta_over_abs_w =
          total_energy_delta/initial_abs_gravitational_energy;
      const double source_adjusted_total_energy_delta_over_abs_w =
          (total_energy_delta-cumulative_core_luminosity_injected
              -budget_relaxation_inertial_work)
          /initial_abs_gravitational_energy;
      const double material_force_l2 = has_material_force
          ? NormRatio(row[material_force_error], row[material_force_norm]) : 0.0;
      const double full_force_l2 = has_full_force
          ? NormRatio(row[full_force_error], row[full_force_norm]) : 0.0;
      const double core_full_force_l2 = has_core_full_force
          ? NormRatio(row[core_full_force_error], row[core_full_force_norm]) : 0.0;
      sample_times.push_back(row[time]);
      radial_ke_series.push_back(radial_ke_fraction);
      nonradial_ke_series.push_back(nonradial_ke_fraction);
      total_perturbation_ke_series.push_back(
          radial_ke_fraction+nonradial_ke_fraction);
      mach_rms_series.push_back(mach_rms);
      mean_radius_series.push_back(mean_radius);
      full_force_series.push_back(full_force_l2);
      csv << row[time] << ',' << row[time]*kCodeTimeSeconds/kDay << ','
          << row[time]*kCodeTimeSeconds/dynamical_time << ','
          << mass_drift << ',' << j_drift << ',' << row[angular_momentum] << ','
          << angular_momentum_breakup_fraction << ',' << energy_drift << ','
          << total_with_radiation_drift << ','
          << total_energy_delta_over_abs_w << ','
          << source_adjusted_total_energy_delta_over_abs_w << ','
          << radiation << ','
          << gas_internal << ','
          << (gas_internal != 0.0 ? radiation/gas_internal : 0.0) << ','
          << mach_rms << ',' << row[mach_max] << ',' << radial_ke_fraction << ','
          << coherent_radial_ke_fraction << ','
          << nonradial_ke_fraction << ',' << mean_radius << ','
          << rms_radius << ',' << virial << ','
          << row[outside_mass]/row[mass] << ',' << row[q_mass]/row[mass] << ','
          << row[q_max] << ',' << surface_mach_interior << ','
          << surface_mach_taper << ',' << surface_mach_dense << ','
          << surface_mach_thin << ',' << high_mach_mass_fraction << ','
          << high_mach_mean_radius << ',' << high_mach_mean_density << ','
          << very_high_mach_mass_fraction << ',' << available_cells << ','
          << sensor_cells << ','
          << amr_cells << ',' << fallback_cells << ','
          << (available_cells > 0.0 ? sensor_cells/available_cells : 0.0) << ','
          << (available_cells > 0.0 ? amr_cells/available_cells : 0.0) << ','
          << fallback_fraction << ',' << fallback_mass_fraction << ','
          << material_force_l2 << ',' << full_force_l2 << ','
          << core_full_force_l2;
      for (const std::size_t column : meshblocks) {
        csv << ',' << (has_meshblocks ? row[column] : 0.0);
      }
      csv << ',' << meshblock_total << ',' << relaxation_delta << ','
          << relaxation_power << ',' << corot_removed << ',' << corot_power
          << '\n';
      maximum_mass_drift = std::max(maximum_mass_drift, std::abs(mass_drift));
      maximum_j_drift = std::max(maximum_j_drift, std::abs(j_drift));
      maximum_angular_momentum_breakup_fraction = std::max(
          maximum_angular_momentum_breakup_fraction,
          angular_momentum_breakup_fraction);
      maximum_energy_drift = std::max(maximum_energy_drift, std::abs(energy_drift));
      maximum_total_with_radiation_drift = std::max(
          maximum_total_with_radiation_drift,
          std::abs(total_with_radiation_drift));
      maximum_mach_rms = std::max(maximum_mach_rms, mach_rms);
      maximum_mach = std::max(maximum_mach, row[mach_max]);
      maximum_mach_interior = std::max(
          maximum_mach_interior, surface_mach_interior);
      maximum_mach_surface_taper = std::max(
          maximum_mach_surface_taper, surface_mach_taper);
      maximum_mach_dense = std::max(maximum_mach_dense, surface_mach_dense);
      maximum_mach_thin = std::max(maximum_mach_thin, surface_mach_thin);
      maximum_mach_gt_0p1_mass_fraction = std::max(
          maximum_mach_gt_0p1_mass_fraction, high_mach_mass_fraction);
      maximum_mach_gt_0p3_mass_fraction = std::max(
          maximum_mach_gt_0p3_mass_fraction, very_high_mach_mass_fraction);
      maximum_virial = std::max(maximum_virial, std::abs(virial));
      maximum_radial_ke_fraction = std::max(
          maximum_radial_ke_fraction, radial_ke_fraction);
      maximum_coherent_radial_ke_fraction = std::max(
          maximum_coherent_radial_ke_fraction, coherent_radial_ke_fraction);
      maximum_nonradial_ke_fraction = std::max(
          maximum_nonradial_ke_fraction, nonradial_ke_fraction);
      maximum_mean_radius_drift = std::max(
          maximum_mean_radius_drift, std::abs(mean_radius_drift));
      maximum_rms_radius_drift = std::max(
          maximum_rms_radius_drift, std::abs(rms_radius_drift));
      if (available_cells > 0.0) {
        maximum_wenoz_sensor_fraction = std::max(
            maximum_wenoz_sensor_fraction, sensor_cells/available_cells);
        maximum_wenoz_amr_fraction = std::max(
            maximum_wenoz_amr_fraction, amr_cells/available_cells);
      }
      maximum_wenoz_fallback_fraction = std::max(
          maximum_wenoz_fallback_fraction, fallback_fraction);
      maximum_wenoz_fallback_mass_fraction = std::max(
          maximum_wenoz_fallback_mass_fraction, fallback_mass_fraction);
      maximum_meshblocks = std::max(maximum_meshblocks, meshblock_total);
      // Each history row reports the artificial update from that completed
      // step.  Fresh runs start with a zero-valued time-zero row, whereas
      // restart histories begin with the first newly completed step.
      maximum_abs_relaxation_inertial_power = std::max(
          maximum_abs_relaxation_inertial_power, std::abs(relaxation_power));
      maximum_relaxation_corot_power = std::max(
          maximum_relaxation_corot_power, corot_power);
      maximum_material_force_l2 = std::max(
          maximum_material_force_l2, material_force_l2);
      maximum_full_force_l2 = std::max(maximum_full_force_l2, full_force_l2);
      maximum_core_full_force_l2 = std::max(
          maximum_core_full_force_l2, core_full_force_l2);
    }

    const std::vector<double>& final = h.rows.back();
    const double final_mechanical = final[hydro_energy]+final[self_energy]
        +final[core_energy];
    const double final_radiation = has_radiation_energy
        ? final[radiation_energy] : 0.0;
    const double final_gas_internal = has_gas_internal_energy
        ? final[gas_internal_energy] : 0.0;
    const double final_gravity_virial = final[self_virial]+final[core_virial];
    const double final_binding = std::abs(final_gravity_virial);
    const double final_total_with_radiation_delta =
        final_mechanical+final_radiation-initial_total_with_radiation;
    const double final_source_adjusted_total_energy_delta =
        final_total_with_radiation_delta-cumulative_core_luminosity_injected
        -budget_relaxation_inertial_work;
    const double final_mean_radius = final[r_mass]/final[mass];
    const double final_rms_radius = std::sqrt(final[r2_mass]/final[mass]);
    const double final_available_cells = has_wenoz ? final[wenoz_cells] : 0.0;
    const double final_fallback_cells = has_wenoz ? final[wenoz_fallback] : 0.0;
    const double final_fallback_mass = has_wenoz
        && wenoz_fallback_mass < h.names.size() ? final[wenoz_fallback_mass] : 0.0;
    const double final_high_mach_mass = has_surface_mach
        ? final[mach_gt_0p1_mass] : 0.0;
    const double final_material_force_l2 = has_material_force
        ? NormRatio(final[material_force_error], final[material_force_norm]) : 0.0;
    const double final_full_force_l2 = has_full_force
        ? NormRatio(final[full_force_error], final[full_force_norm]) : 0.0;
    const double final_core_full_force_l2 = has_core_full_force
        ? NormRatio(final[core_full_force_error], final[core_full_force_norm]) : 0.0;
    const double dynamical_time_code = dynamical_time/kCodeTimeSeconds;
    // Restart histories normally begin at the restart's absolute simulation
    // time.  The final absolute time therefore cannot be used as evidence
    // that this history itself covers several dynamical times.
    const double history_duration_tdyn =
        (sample_times.back()-sample_times.front())/dynamical_time_code;
    const double late_window_start = std::max(
        sample_times.front(), sample_times.back()-late_window_tdyn*dynamical_time_code);
    const double late_window_duration_tdyn =
        (sample_times.back()-late_window_start)/dynamical_time_code;
    const WindowStats late_radial_ke = SummarizeWindow(
        sample_times, radial_ke_series, late_window_start, dynamical_time_code);
    const WindowStats late_nonradial_ke = SummarizeWindow(
        sample_times, nonradial_ke_series, late_window_start, dynamical_time_code);
    const WindowStats late_total_perturbation_ke = SummarizeWindow(
        sample_times, total_perturbation_ke_series,
        late_window_start, dynamical_time_code);
    const WindowStats late_mach_rms = SummarizeWindow(
        sample_times, mach_rms_series, late_window_start, dynamical_time_code);
    const WindowStats late_mean_radius = SummarizeWindow(
        sample_times, mean_radius_series, late_window_start, dynamical_time_code);
    const WindowStats late_full_force = SummarizeWindow(
        sample_times, full_force_series, late_window_start, dynamical_time_code);
    double initial_meshblock_total = 0.0;
    double final_meshblock_total = 0.0;
    if (has_meshblocks) {
      for (const std::size_t column : meshblocks) {
        initial_meshblock_total += initial[column];
        final_meshblock_total += final[column];
      }
    }
    std::ofstream json(argv[3]);
    if (!json) throw std::runtime_error("cannot create JSON output");
    json << std::scientific << std::setprecision(12) << "{\n";
    if (boundary_luminosity < h.names.size()) {
      // Advected boundary energy and gravity fluxes remain unaccounted for.
      // This residual is not a complete numerical conservation error.
      json << "  \"cumulative_boundary_radiation_escaped_erg\": "
           << cumulative_boundary_radiation_escaped << ",\n"
           << "  \"escaped_radiation_over_injected_energy\": ";
      if (cumulative_core_luminosity_injected > 0.0)
        json << cumulative_boundary_radiation_escaped/cumulative_core_luminosity_injected;
      else json << "null";
      json << ",\n  \"source_and_radiative_boundary_adjusted_energy_delta_over_abs_W\": "
           << (initial_abs_gravitational_energy > 0.0
               ? (final_source_adjusted_total_energy_delta+cumulative_boundary_radiation_escaped)
                   /initial_abs_gravitational_energy : 0.0) << ",\n";
    }
    json << "  \"samples\": " << h.rows.size() << ",\n"
         << "  \"final_time_code\": " << h.rows.back()[time] << ",\n"
         << "  \"final_time_over_tdyn\": "
         << h.rows.back()[time]*kCodeTimeSeconds/dynamical_time << ",\n"
         << "  \"history_duration_over_tdyn\": "
         << history_duration_tdyn << ",\n"
         << "  \"stability_assessment_minimum_duration_tdyn\": "
         << kMinimumStabilityAssessmentDurationTdyn << ",\n"
         << "  \"eligible_for_stability_assessment\": "
         << (history_duration_tdyn+kDurationToleranceTdyn
                 >= kMinimumStabilityAssessmentDurationTdyn
             ? "true" : "false") << ",\n"
         << "  \"stability_assessment_status\": \""
         << (history_duration_tdyn+kDurationToleranceTdyn
                 >= kMinimumStabilityAssessmentDurationTdyn
             ? "eligible" : "preflight_only") << "\",\n"
         << "  \"final_mass_relative_drift\": "
         << Relative(final[mass], initial[mass]) << ",\n"
         << "  \"initial_angular_momentum_breakup_fraction\": "
         << initial_angular_momentum_breakup_fraction << ",\n"
         << "  \"has_significant_initial_angular_momentum\": "
         << (initial_has_significant_angular_momentum ? "true" : "false")
         << ",\n"
         << "  \"final_J_relative_drift\": "
         << (initial_has_significant_angular_momentum
             ? Relative(final[angular_momentum], initial[angular_momentum]) : 0.0)
         << ",\n"
         << "  \"final_angular_momentum_g_cm2_s\": "
         << final[angular_momentum] << ",\n"
         << "  \"final_angular_momentum_breakup_fraction\": "
         << std::abs(final[angular_momentum])
             /(final[mass]*std::sqrt(kGravitationalConstant*final[mass]
                 *final_mean_radius)) << ",\n"
         << "  \"final_mechanical_energy_relative_drift\": "
         << Relative(final_mechanical, initial_mechanical) << ",\n"
         << "  \"final_total_energy_with_radiation_relative_drift\": "
         << Relative(final_mechanical+final_radiation,
                     initial_total_with_radiation) << ",\n"
         << "  \"final_total_energy_with_radiation_delta_over_abs_W\": "
         << (initial_abs_gravitational_energy > 0.0
                 ? final_total_with_radiation_delta
                     /initial_abs_gravitational_energy
                 : 0.0)
         << ",\n"
         << "  \"final_source_adjusted_total_energy_delta_over_abs_W\": "
         << (initial_abs_gravitational_energy > 0.0
                 ? final_source_adjusted_total_energy_delta
                     /initial_abs_gravitational_energy
                 : 0.0)
         << ",\n"
         << "  \"initial_radiation_energy_erg\": " << initial_radiation << ",\n"
         << "  \"final_radiation_energy_erg\": " << final_radiation << ",\n"
         << "  \"final_gas_internal_energy_erg\": " << final_gas_internal << ",\n"
         << "  \"final_radiation_to_gas_internal_energy\": "
         << (final_gas_internal != 0.0
             ? final_radiation/final_gas_internal : 0.0) << ",\n"
         << "  \"final_radial_mach_rms\": "
         << std::sqrt(std::max(0.0, final[mach2_mass]/final[mass])) << ",\n"
         << "  \"final_radial_mach_max\": " << final[mach_max] << ",\n"
         << "  \"final_radial_mach_max_interior\": "
         << (has_surface_mach ? final[mach_max_interior] : 0.0) << ",\n"
         << "  \"final_radial_mach_max_surface_taper\": "
         << (has_surface_mach ? final[mach_max_surface_taper] : 0.0) << ",\n"
         << "  \"final_radial_mach_max_rho_ge_surface\": "
         << (has_surface_mach ? final[mach_max_dense] : 0.0) << ",\n"
         << "  \"final_radial_mach_max_rho_lt_surface\": "
         << (has_surface_mach ? final[mach_max_thin] : 0.0) << ",\n"
         << "  \"final_radial_mach_gt_0p1_mass_fraction\": "
         << (final[mass] > 0.0 ? final_high_mach_mass/final[mass] : 0.0) << ",\n"
         << "  \"final_radial_mach_gt_0p1_mean_radius_cm\": "
         << (final_high_mach_mass > 0.0
             ? final[mach_gt_0p1_r_mass]/final_high_mach_mass : 0.0) << ",\n"
         << "  \"final_radial_mach_gt_0p1_geometric_mean_density_g_cm3\": "
         << (final_high_mach_mass > 0.0
             ? std::exp(final[mach_gt_0p1_logrho_mass]/final_high_mach_mass)
             : 0.0) << ",\n"
         << "  \"final_radial_mach_gt_0p3_mass_fraction\": "
         << (has_surface_mach && final[mass] > 0.0
             ? final[mach_gt_0p3_mass]/final[mass] : 0.0) << ",\n"
         << "  \"final_radial_ke_over_abs_W\": "
         << final[radial_ke]/final_binding << ",\n"
         << "  \"final_coherent_radial_ke_over_radial_ke\": "
         << (final[radial_ke] > 0.0
             ? final[radial_momentum]*final[radial_momentum]
                 /(2.0*final[mass]*final[radial_ke]) : 0.0) << ",\n"
         << "  \"final_nonradial_perturbation_ke_over_abs_W\": "
         << final[nonradial_ke]/final_binding << ",\n"
         << "  \"final_mean_radius_relative_drift\": "
         << Relative(final_mean_radius, initial_mean_radius) << ",\n"
         << "  \"final_rms_radius_relative_drift\": "
         << Relative(final_rms_radius, initial_rms_radius) << ",\n"
         << "  \"final_virial_relative_residual\": "
         << (2.0*final[kinetic]+final[pressure_virial]+final_gravity_virial)
             /final_binding << ",\n"
         << "  \"final_wenoz_plm_fallback_fraction\": "
         << (final_available_cells > 0.0
             ? final_fallback_cells/final_available_cells : 0.0) << ",\n"
         << "  \"final_wenoz_plm_fallback_stellar_mass_fraction\": "
         << (final[mass] > 0.0 ? final_fallback_mass/final[mass] : 0.0) << ",\n"
         << "  \"final_material_force_l2_relative\": "
         << final_material_force_l2 << ",\n"
         << "  \"final_full_force_l2_relative\": " << final_full_force_l2
         << ",\n"
         << "  \"final_core_region_full_force_l2_relative\": "
         << final_core_full_force_l2 << ",\n"
         << "  \"late_window_duration_tdyn\": "
         << late_window_duration_tdyn << ",\n"
         << "  \"late_window_samples\": " << late_radial_ke.samples << ",\n"
         << "  \"late_radial_ke_mean_over_abs_W\": "
         << late_radial_ke.mean << ",\n"
         << "  \"late_radial_ke_fractional_stddev\": "
         << late_radial_ke.fractional_standard_deviation << ",\n"
         << "  \"late_radial_ke_relative_slope_per_tdyn\": "
         << late_radial_ke.relative_slope_per_window << ",\n"
         << "  \"late_nonradial_ke_mean_over_abs_W\": "
         << late_nonradial_ke.mean << ",\n"
         << "  \"late_nonradial_ke_fractional_stddev\": "
         << late_nonradial_ke.fractional_standard_deviation << ",\n"
         << "  \"late_nonradial_ke_relative_slope_per_tdyn\": "
         << late_nonradial_ke.relative_slope_per_window << ",\n"
         << "  \"late_total_perturbation_ke_mean_over_abs_W\": "
         << late_total_perturbation_ke.mean << ",\n"
         << "  \"late_total_perturbation_ke_fractional_stddev\": "
         << late_total_perturbation_ke.fractional_standard_deviation << ",\n"
         << "  \"late_total_perturbation_ke_relative_slope_per_tdyn\": "
         << late_total_perturbation_ke.relative_slope_per_window << ",\n"
         << "  \"late_radial_mach_rms_mean\": " << late_mach_rms.mean << ",\n"
         << "  \"late_radial_mach_rms_fractional_stddev\": "
         << late_mach_rms.fractional_standard_deviation << ",\n"
         << "  \"late_radial_mach_rms_relative_slope_per_tdyn\": "
         << late_mach_rms.relative_slope_per_window << ",\n"
         << "  \"late_mean_radius_cm\": " << late_mean_radius.mean << ",\n"
         << "  \"late_mean_radius_fractional_stddev\": "
         << late_mean_radius.fractional_standard_deviation << ",\n"
         << "  \"late_mean_radius_relative_slope_per_tdyn\": "
         << late_mean_radius.relative_slope_per_window << ",\n"
         << "  \"late_full_force_l2_mean\": " << late_full_force.mean << ",\n"
         << "  \"late_full_force_l2_fractional_stddev\": "
         << late_full_force.fractional_standard_deviation << ",\n"
         << "  \"late_full_force_l2_relative_slope_per_tdyn\": "
         << late_full_force.relative_slope_per_window << ",\n"
         << "  \"initial_meshblocks\": " << initial_meshblock_total << ",\n"
         << "  \"final_meshblocks\": " << final_meshblock_total << ",\n"
         << "  \"maximum_meshblocks\": " << maximum_meshblocks << ",\n";
    for (std::size_t level = 0; level < meshblocks.size(); ++level) {
      json << "  \"final_meshblocks_L" << level << "\": "
           << (has_meshblocks ? final[meshblocks[level]] : 0.0) << ",\n";
    }
    json
         << "  \"has_relaxation_diagnostics\": "
         << (has_relaxation ? "true" : "false") << ",\n"
         << "  \"cumulative_relaxation_inertial_work_erg\": "
         << cumulative_relaxation_inertial_work << ",\n"
         << "  \"cumulative_relaxation_inertial_work_over_abs_W\": "
         << (initial_abs_gravitational_energy > 0.0
                 ? cumulative_relaxation_inertial_work
                     /initial_abs_gravitational_energy
                 : 0.0)
         << ",\n"
         << "  \"cumulative_relaxation_corot_ke_removed_erg\": "
         << cumulative_relaxation_corot_removed << ",\n"
         << "  \"cumulative_relaxation_corot_ke_removed_over_abs_W\": "
         << (initial_abs_gravitational_energy > 0.0
                 ? cumulative_relaxation_corot_removed
                     /initial_abs_gravitational_energy
                 : 0.0)
         << ",\n"
         << "  \"cumulative_core_luminosity_injected_erg\": "
         << cumulative_core_luminosity_injected << ",\n"
         << "  \"cumulative_core_luminosity_injected_over_abs_W\": "
         << (initial_abs_gravitational_energy > 0.0
                 ? cumulative_core_luminosity_injected
                     /initial_abs_gravitational_energy
                 : 0.0)
         << ",\n"
         << "  \"maximum_abs_relaxation_inertial_power_erg_s\": "
         << maximum_abs_relaxation_inertial_power << ",\n"
         << "  \"maximum_relaxation_corot_power_erg_s\": "
         << maximum_relaxation_corot_power << ",\n"
         << "  \"maximum_material_force_l2_relative\": "
         << maximum_material_force_l2 << ",\n"
         << "  \"maximum_full_force_l2_relative\": "
         << maximum_full_force_l2 << ",\n"
         << "  \"maximum_core_region_full_force_l2_relative\": "
         << maximum_core_full_force_l2 << ",\n"
         << "  \"maximum_abs_mass_relative_drift\": " << maximum_mass_drift << ",\n"
         << "  \"maximum_abs_J_relative_drift\": " << maximum_j_drift << ",\n"
         << "  \"maximum_angular_momentum_breakup_fraction\": "
         << maximum_angular_momentum_breakup_fraction << ",\n"
         << "  \"maximum_abs_mechanical_energy_relative_drift\": "
         << maximum_energy_drift << ",\n"
         << "  \"maximum_abs_total_energy_with_radiation_relative_drift\": "
         << maximum_total_with_radiation_drift << ",\n"
         << "  \"maximum_radial_mach_rms\": " << maximum_mach_rms << ",\n"
         << "  \"maximum_radial_mach\": " << maximum_mach << ",\n"
         << "  \"maximum_radial_mach_interior\": "
         << maximum_mach_interior << ",\n"
         << "  \"maximum_radial_mach_surface_taper\": "
         << maximum_mach_surface_taper << ",\n"
         << "  \"maximum_radial_mach_rho_ge_surface\": "
         << maximum_mach_dense << ",\n"
         << "  \"maximum_radial_mach_rho_lt_surface\": "
         << maximum_mach_thin << ",\n"
         << "  \"maximum_radial_mach_gt_0p1_mass_fraction\": "
         << maximum_mach_gt_0p1_mass_fraction << ",\n"
         << "  \"maximum_radial_mach_gt_0p3_mass_fraction\": "
         << maximum_mach_gt_0p3_mass_fraction << ",\n"
         << "  \"maximum_abs_virial_relative_residual\": " << maximum_virial << ",\n"
         << "  \"maximum_radial_ke_over_abs_W\": "
         << maximum_radial_ke_fraction << ",\n"
         << "  \"maximum_coherent_radial_ke_over_radial_ke\": "
         << maximum_coherent_radial_ke_fraction << ",\n"
         << "  \"maximum_nonradial_perturbation_ke_over_abs_W\": "
         << maximum_nonradial_ke_fraction << ",\n"
         << "  \"maximum_abs_mean_radius_relative_drift\": "
         << maximum_mean_radius_drift << ",\n"
         << "  \"maximum_abs_rms_radius_relative_drift\": "
         << maximum_rms_radius_drift << ",\n"
         << "  \"maximum_wenoz_sensor_fallback_fraction\": "
         << maximum_wenoz_sensor_fraction << ",\n"
         << "  \"maximum_wenoz_amr_fallback_fraction\": "
         << maximum_wenoz_amr_fraction << ",\n"
         << "  \"maximum_wenoz_plm_fallback_fraction\": "
         << maximum_wenoz_fallback_fraction << ",\n"
         << "  \"maximum_wenoz_plm_fallback_stellar_mass_fraction\": "
         << maximum_wenoz_fallback_mass_fraction << "\n"
         << "}\n";
  } catch (const std::exception& error) {
    std::cerr << "analyze_relaxation_history: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
