/* Diagnostic-only PMPI counters for WOR-227 CPU communication baselines.
 * Counts all MPI calls in the process; it does not isolate multigrid traffic.
 * Build with the same MPI installation as Athena++:
 *   mpiicx -O2 -fPIC -shared mpi_call_counts.c -o libwor227_mpi_counts.so
 * Run with LD_PRELOAD=.../libwor227_mpi_counts.so, outside timing A/B runs.
 */
#include <mpi.h>
#include <stdio.h>

static long long isend_calls, irecv_calls, isend_bytes, irecv_bytes;
static long long test_calls, wait_calls, waitall_calls, iprobe_calls;
static long long allreduce_calls;

int MPI_Isend(const void *buf, int count, MPI_Datatype datatype, int dest, int tag,
              MPI_Comm comm, MPI_Request *request) {
  int size = 0;
  PMPI_Type_size(datatype, &size);
  ++isend_calls;
  isend_bytes += (long long)count * size;
  return PMPI_Isend(buf, count, datatype, dest, tag, comm, request);
}

int MPI_Irecv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
              MPI_Comm comm, MPI_Request *request) {
  int size = 0;
  PMPI_Type_size(datatype, &size);
  ++irecv_calls;
  irecv_bytes += (long long)count * size;
  return PMPI_Irecv(buf, count, datatype, source, tag, comm, request);
}

int MPI_Test(MPI_Request *request, int *flag, MPI_Status *status) {
  ++test_calls;
  return PMPI_Test(request, flag, status);
}

int MPI_Wait(MPI_Request *request, MPI_Status *status) {
  ++wait_calls;
  return PMPI_Wait(request, status);
}

int MPI_Waitall(int count, MPI_Request array_of_requests[],
                MPI_Status array_of_statuses[]) {
  ++waitall_calls;
  return PMPI_Waitall(count, array_of_requests, array_of_statuses);
}

int MPI_Iprobe(int source, int tag, MPI_Comm comm, int *flag, MPI_Status *status) {
  ++iprobe_calls;
  return PMPI_Iprobe(source, tag, comm, flag, status);
}

int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                  MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
  ++allreduce_calls;
  return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

int MPI_Finalize(void) {
  int rank = -1;
  PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
  fprintf(stderr,
          "WOR227_MPI_COUNTS rank=%d isend=%lld irecv=%lld "
          "isend_bytes=%lld irecv_bytes=%lld test=%lld wait=%lld "
          "waitall=%lld iprobe=%lld allreduce=%lld\n",
          rank, isend_calls, irecv_calls, isend_bytes, irecv_bytes,
          test_calls, wait_calls, waitall_calls, iprobe_calls, allreduce_calls);
  fflush(stderr);
  return PMPI_Finalize();
}
