! HD-only counterpart of the isolated LTE sine initializer.
module mod_usr
  use mod_hd
  implicit none
  double precision, parameter :: pi=3.1415926535897932384626433832795d0
  double precision, parameter :: rho0=1000.d0, p0=600.d0
contains
  subroutine usr_init()
    {^IFTHREED call set_coordinate_system("Cartesian_3D")}
    usr_init_one_grid => initial_conditions
    call hd_activate()
  end subroutine usr_init

  subroutine initial_conditions(ixI^L,ixO^L,w,x)
    use mod_global_parameters
    integer, intent(in) :: ixI^L, ixO^L
    double precision, intent(in) :: x(ixI^S,1:ndim)
    double precision, intent(inout) :: w(ixI^S,1:nw)
    double precision :: shape(ixI^S)
    shape(ixI^S) = sin(2.d0*pi*x(ixI^S,1))*sin(2.d0*pi*x(ixI^S,2))*sin(2.d0*pi*x(ixI^S,3))
    w(ixI^S,rho_) = rho0*(1.d0+0.05d0*shape(ixI^S))
    w(ixI^S,p_) = p0*(1.d0+0.02d0*shape(ixI^S))
    w(ixI^S,mom(1)) = 0.d0
    w(ixI^S,mom(2)) = 0.d0
    w(ixI^S,mom(3)) = 0.d0
    call hd_to_conserved(ixI^L,ixO^L,w,x)
  end subroutine initial_conditions
end module mod_usr
