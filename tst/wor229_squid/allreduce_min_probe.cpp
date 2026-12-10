#include <mpi.h>
#include <cstdio>

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = -1, size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  double values[4] = {static_cast<double>(rank), 1.0, 2.0, 3.0};
  const double started = MPI_Wtime();
  const int status = MPI_Allreduce(MPI_IN_PLACE, values, 4, MPI_DOUBLE,
                                   MPI_MIN, MPI_COMM_WORLD);
  const double elapsed = MPI_Wtime() - started;
  if (rank == 0) {
    std::printf("ranks=%d status=%d min0=%.17g elapsed_s=%.9g\n",
                size, status, values[0], elapsed);
    std::fflush(stdout);
  }
  MPI_Finalize();
  return (status == MPI_SUCCESS && size == 9728 && values[0] == 0.0) ? 0 : 1;
}
