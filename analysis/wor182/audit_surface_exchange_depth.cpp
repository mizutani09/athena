// Spherical initial-profile audit; not an evolved 3D optical-depth measurement.
// Input: CSV from audit_radiative_transport.cpp. Exterior atmosphere omitted.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
struct Row { double r, rho, kappa; };
int main(int argc, char** argv) {
  try {
    if (argc < 3) throw std::runtime_error("usage: audit INPUT.csv CUT_RADIUS_CM [...]");
    std::ifstream in(argv[1]);
    if (!in) throw std::runtime_error("cannot open CSV");
    std::string line;
    std::getline(in, line);
    if (line.find("radius_cm,radius_Rsun,density_g_cm3,temperature_K,pressure_dyn_cm2,rosseland_cm2_g") != 0)
      throw std::runtime_error("unexpected transport CSV schema");
    std::vector<Row> rows;
    while (std::getline(in,line)) {
      if (line.empty()) continue;
      std::stringstream ss(line);
      std::vector<double> x;
      std::string field;
      while (std::getline(ss,field,',')) x.push_back(std::stod(field));
      if (x.size()<6 || !std::isfinite(x[0]+x[2]+x[5])
          || x[2]<=0 || x[5]<0 || (!rows.empty() && x[0]<=rows.back().r))
        throw std::runtime_error("invalid profile row");
      rows.push_back({x[0],x[2],x[5]});
    }
    if (rows.size()<2) throw std::runtime_error("insufficient samples");
    std::cout << std::scientific << std::setprecision(10);
    std::cout << "cut_radius_cm,tau_to_profile_edge,gas_mass_outside_Msun\n";
    const double pi=std::acos(-1.0);
    for (int arg=2;arg<argc;++arg) {
      const double cut=std::stod(argv[arg]);
      if (!std::isfinite(cut) || cut<rows.front().r || cut>=rows.back().r)
        throw std::runtime_error("cut outside profile");
      double tau=0, mass=0;
      for (std::size_t i=1;i<rows.size();++i) {
        const Row& a=rows[i-1]; const Row& b=rows[i];
        if (b.r<=cut) continue;
        const double r=std::max(cut,a.r), f=(r-a.r)/(b.r-a.r);
        const double extinction=(1-f)*a.rho*a.kappa+f*b.rho*b.kappa;
        const double shell_mass=(1-f)*a.r*a.r*a.rho+f*b.r*b.r*b.rho;
        tau+=0.5*(b.r-r)*(extinction+b.rho*b.kappa);
        mass+=2*pi*(b.r-r)*(shell_mass+b.r*b.r*b.rho);
      }
      std::cout << cut << ',' << tau << ',' << mass/1.98847e33 << '\n';
    }
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
