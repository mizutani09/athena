// Aggregate rank-local committed NR-FLD ledgers. Missing or duplicated ranks
// are fatal: a partial MPI stdout must never be interpreted as conservation.
#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
struct Group {
  std::set<int> ranks;
  std::map<std::string,long double> sum;
  long double dt=0;
  bool partition=true;
};
int main(int argc,char** argv) {
  if(argc!=3) { std::cerr << "usage: analyze_energy_ledger STDOUT EXPECTED_RANKS\n"; return 2; }
  try {
    const int expected=std::stoi(argv[2]);
    std::ifstream in(argv[1]);
    if(!in || expected<1) throw std::runtime_error("invalid input");
    std::map<std::pair<int,int>,Group> groups;
    const std::vector<std::string> fields={"gas_delta","radiation_delta","diffusion_delta",
        "marshak_delta","interior_delta","balance","gas_constraint_cells",
        "rad_constraint_cells","gas_constraint_balance","rad_constraint_balance",
        "unconstrained_balance","pressure_floor_balance","temperature_floor_balance"};
    std::string line;
    while(std::getline(in,line)) {
      if(line.find("[NR_ENERGY_LEDGER]")!=0) continue;
      std::istringstream stream(line); std::string token;
      std::map<std::string,std::string> values;
      while(stream>>token) {
        const auto p=token.find('=');
        if(p!=std::string::npos) values[token.substr(0,p)]=token.substr(p+1);
      }
      auto key=std::make_pair(std::stoi(values.at("cycle")),std::stoi(values.at("stage")));
      auto& g=groups[key];
      const int rank=std::stoi(values.at("rank"));
      if(rank<0 || rank>=expected || !g.ranks.insert(rank).second)
        throw std::runtime_error("invalid/duplicate rank in ledger");
      const long double dt=std::stold(values.at("dt"));
      if(g.ranks.size()>1 && dt!=g.dt) throw std::runtime_error("rank dt mismatch");
      g.dt=dt;
      for(std::size_t i=0;i<fields.size();++i) {
        auto it=values.find(fields[i]);
        if(it==values.end()) {
          if(i<6) throw std::runtime_error("incomplete energy record");
          g.partition=false;
        } else g.sum[fields[i]]+=std::stold(it->second);
      }
    }
    if(groups.empty()) throw std::runtime_error("no energy ledger");
    std::cout<<"cycle,stage,ranks,dt_code,floor_partition_available";
    for(auto& field:fields) std::cout<<','<<field;
    std::cout<<'\n'<<std::scientific<<std::setprecision(16);
    for(auto& item:groups) {
      auto& g=item.second;
      if(static_cast<int>(g.ranks.size())!=expected) throw std::runtime_error("missing ranks");
      std::cout<<item.first.first<<','<<item.first.second<<','<<g.ranks.size()<<','
               <<g.dt<<','<<g.partition;
      for(std::size_t i=0;i<fields.size();++i) {
        std::cout<<',';
        if(i>=6 && !g.partition) std::cout<<"nan";
        else std::cout<<g.sum[fields[i]];
      }
      std::cout<<'\n';
    }
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
