CXX ?= mpicxx
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -pedantic -DUSE_MPI -DOMPI_SKIP_MPICXX
LIS_PREFIX ?= /tmp/wor196-lis-install

all: nrfld_solver_poc

nrfld_solver_poc: nrfld_solver_poc.cpp
	$(CXX) $(CXXFLAGS) -I$(LIS_PREFIX)/include $< -L$(LIS_PREFIX)/lib -llis -lm -o $@

clean:
	rm -f nrfld_solver_poc

.PHONY: all clean
