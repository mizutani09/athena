! Isolated sine initializer for the native RAMSES hydro solver.
subroutine condinit(x,u,dx,nn)
  use amr_commons
  use hydro_parameters
  implicit none
  integer :: nn, i
  real(dp) :: dx, shape, rho, pressure
  real(dp), parameter :: pi=3.1415926535897932384626433832795_dp
  real(dp), dimension(1:nvector,1:nvar) :: u
  real(dp), dimension(1:nvector,1:ndim) :: x
  u=0.0_dp
  do i=1,nn
    shape=sin(2.0_dp*pi*x(i,1))*sin(2.0_dp*pi*x(i,2))*sin(2.0_dp*pi*x(i,3))
    rho=1000.0_dp*(1.0_dp+0.05_dp*shape)
    pressure=600.0_dp*(1.0_dp+0.02_dp*shape)
    u(i,1)=rho
    u(i,neul)=pressure/(gamma-1.0_dp)
  enddo
end subroutine condinit
