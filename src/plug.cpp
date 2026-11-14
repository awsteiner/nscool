/* Minimal driver: load the three tables from <dir>, run the cooling
   calculation, and write the cooling curve to <out>.

     plug <dir> <out> <eta> [<gaps> [<tc_dump>]]

   <gaps>: text table k_F [fm^-1], Delta_p [MeV], Delta_Lambda [MeV] and
   optionally Delta_n3P2 [MeV], replacing the built-in proton and Lambda 1S0
   gaps and the neutron 3P2 gap ("-" or absent: the built-in models). <tc_dump>: write k_F and T_c of every core zone as the
   Fortran core uses them (channels p, Lambda, and n = neutron 1S0+3P2
   combined; built-in models when no table is given), for checks. */
#include <iostream>
#include <string>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include "nscool_wrap.h"

int main(int argc, char *argv[]) {
  std::string dir = (argc > 1) ? argv[1] : ".";
  std::string out = (argc > 2) ? argv[2] : "cool_curve.o2";
  double eta_in = (argc > 3) ? atof(argv[3]) : 0.0;

  nscool_wrap nw(dir);
  nscool_wrap_ptrs.resize(1);
  nscool_wrap_ptrs[0] = &nw;
  nw.main_out_it = 1000000;          // suppress per-step printing
  nw.eta = eta_in;                   // 0 = iron envelope, ~1 = max light-element
  std::string gaps = (argc > 4) ? argv[4] : "-";
  std::string dump = (argc > 5) ? argv[5] : "";
  if (gaps != "-") {
    try {
      nw.load_gap_table(gaps);
    } catch (std::exception &e) {
      std::cout << "FAIL " << e.what() << std::endl;
      return 1;
    }
  }

  int ret = nw.run(0);
  size_t n = nw.v_time.size();
  if (n == 0) {
    std::cout << "FAIL ret=" << ret << " no points" << std::endl;
    return 1;
  }
  nw.write_cool_curve(out);
  if (!dump.empty()) {
    std::ofstream fd(dump.c_str());
    fd.precision(10);
    fd << "# channel zone k_F[fm^-1] T_c[K]; gap table: "
       << (nw.gap_table ? nw.gap_file : "none") << "\n";
    for (size_t i=0;i<nw.tc_p_used.size();i++)
      fd << "p " << i << " " << nw.kf_p_used[i] << " " << nw.tc_p_used[i] << "\n";
    for (size_t i=0;i<nw.tc_l_used.size();i++)
      fd << "L " << i << " " << nw.kf_l_used[i] << " " << nw.tc_l_used[i] << "\n";
    for (size_t i=0;i<nw.tc_n_used.size();i++)
      fd << "n " << i << " " << nw.kf_n_used[i] << " " << nw.tc_n_used[i] << "\n";
  }
  std::cout << "OK n=" << n
            << " t_last=" << nw.v_time[n-1]
            << " T_last=" << nw.v_tptr[n-1] << std::endl;
  return 0;
}
