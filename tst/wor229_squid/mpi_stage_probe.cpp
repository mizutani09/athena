#include <mpi.h>
#include <cstdio>

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = -1, size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (rank == 0) {
    std::printf("stage=after_init ranks=%d\n", size);
    std::fflush(stdout);
  }
  double values[4] = {static_cast<double>(rank), 1.0, 2.0, 3.0};
  const double start = MPI_Wtime();
  const int reduction_status = MPI_Allreduce(
      MPI_IN_PLACE, values, 4, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("stage=after_allreduce status=%d min0=%.17g elapsed_s=%.9g\n",
                reduction_status, values[0], MPI_Wtime() - start);
    std::fflush(stdout);
  }
  const int barrier_status = MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("stage=after_barrier status=%d\n", barrier_status);
    std::fflush(stdout);
  }
  const int finalize_status = MPI_Finalize();
  if (rank == 0) {
    std::printf("stage=after_finalize status=%d\n", finalize_status);
    std::fflush(stdout);
  }
  return (reduction_status == MPI_SUCCESS && barrier_status == MPI_SUCCESS &&
          finalize_status == MPI_SUCCESS && values[0] == 0.0) ? 0 : 1;
}
