! Isolated sine initializer for the native RAMSES hydro+FLD solver.
subroutine condinit(x,u,dx,nn)
  use amr_commons
  use hydro_parameters
  implicit none
  integer :: nn, i
  real(dp) :: dx, shape, rho, pressure, erad
  real(dp), parameter :: pi=3.1415926535897932384626433832795_dp
  real(dp), parameter :: arcode=5.08803471751955971e+00_dp
  real(dp), dimension(1:nvector,1:nvar) :: u
  real(dp), dimension(1:nvector,1:ndim) :: x
  u=0.0_dp
  do i=1,nn
    shape=sin(2.0_dp*pi*x(i,1))*sin(2.0_dp*pi*x(i,2))*sin(2.0_dp*pi*x(i,3))
    rho=1000.0_dp*(1.0_dp+0.05_dp*shape)
    pressure=600.0_dp*(1.0_dp+0.02_dp*shape)
    erad=arcode*(pressure/rho)**4
    u(i,1)=rho
    u(i,neul)=pressure/(gamma-1.0_dp)+erad
    u(i,firstindex_er+1)=erad
    if (nvar>firstindex_er+1) u(i,nvar)=pressure
  enddo
end subroutine condinit
