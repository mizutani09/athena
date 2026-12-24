! Comparison-only initializer for the publication HD+FLD LTE weak problem.
module mod_usr
  use mod_rhd
  use mod_fld
  implicit none
  double precision, parameter :: pi=3.1415926535897932384626433832795d0
  double precision, parameter :: rho0=1000.d0, p0=600.d0
  double precision, parameter :: da=0.05d0, pa=0.02d0
  double precision :: arcode
contains
  subroutine usr_init()
    {^IFTHREED call set_coordinate_system("Cartesian_3D")}
    usr_set_parameters => initglobaldata_usr
    usr_init_one_grid => initial_conditions
    call rhd_activate()
  end subroutine usr_init

  subroutine initglobaldata_usr
    use mod_global_parameters
    unit_density = 1.d-18
    unit_length = 1.495978707d13
    unit_pressure = 1.d-9
    unit_velocity = sqrt(unit_pressure/unit_density)
    unit_time = unit_length/unit_velocity
    unit_temperature = 2.86368495203075142e+01
    unit_numberdensity = unit_pressure/(unit_temperature*const_kB)
    unit_radflux = unit_velocity*unit_pressure
    unit_opacity = 1.d0/(unit_density*unit_length)
    arcode = const_rad_a*unit_temperature**4/unit_pressure
    if (mype==0) print *, 'AR_CODE=',arcode,' T_UNIT_K=',unit_temperature
  end subroutine initglobaldata_usr

  subroutine initial_conditions(ixI^L,ixO^L,w,x)
    use mod_global_parameters
    integer, intent(in) :: ixI^L, ixO^L
    double precision, intent(in) :: x(ixI^S,1:ndim)
    double precision, intent(inout) :: w(ixI^S,1:nw)
    double precision :: shape(ixI^S), rho(ixI^S), pressure(ixI^S)
    shape(ixI^S) = sin(2.d0*pi*x(ixI^S,1))*sin(2.d0*pi*x(ixI^S,2))*sin(2.d0*pi*x(ixI^S,3))
    rho(ixI^S) = rho0*(1.d0+da*shape(ixI^S))
    pressure(ixI^S) = p0*(1.d0+pa*shape(ixI^S))
    w(ixI^S,rho_) = rho(ixI^S)
    w(ixI^S,mom(1)) = 0.d0
    w(ixI^S,mom(2)) = 0.d0
    w(ixI^S,mom(3)) = 0.d0
    w(ixI^S,e_) = pressure(ixI^S)/(rhd_gamma-1.d0)
    w(ixI^S,r_e) = arcode*(pressure(ixI^S)/rho(ixI^S))**4
  end subroutine initial_conditions
end module mod_usr
