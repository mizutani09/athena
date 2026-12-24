! Comparison-only 3D radiative acoustic eigenmode. No external forcing.
module mod_usr
  use mod_rhd
  use mod_fld
  implicit none
  double precision, parameter :: amp=1.d-4
  double precision, parameter :: box=3.7416573867739413d0
  double precision, parameter :: twopi=6.2831853071795864769d0
  double precision, parameter :: k1=twopi/box, k2=2.d0*twopi/box, k3=3.d0*twopi/box
  double precision, parameter :: kmag=twopi
  double precision, parameter :: v_re=-1.001443401168274d0
  double precision, parameter :: v_im=-0.050747724705153797d0
  double precision, parameter :: eg_re=1.5000917745414666d0
  double precision, parameter :: eg_im=0.02979745192184861d0
  double precision, parameter :: er_re=0.00075711345925832745d0
  double precision, parameter :: er_im=0.24533094033798558d0
  double precision :: erad0, egas0
contains
  subroutine usr_init()
    {^IFTHREED call set_coordinate_system("Cartesian_3D")}
    usr_set_parameters => initglobaldata_usr
    usr_init_one_grid => initial_conditions
    call rhd_activate()
  end subroutine usr_init

  subroutine initglobaldata_usr
    use mod_global_parameters
    unit_velocity = const_c/1.d3
    unit_density = 0.0023943931675893203d0
    unit_length = 1.d0
    unit_pressure = unit_density*unit_velocity**2
    unit_time = unit_length/unit_velocity
    unit_numberdensity = unit_density/((1.d0+4.d0*He_abundance)*const_mp)
    unit_temperature = unit_pressure/((2.d0+3.d0*He_abundance)*unit_numberdensity*const_kB)
    unit_radflux = unit_velocity*unit_pressure
    unit_opacity = 1.d0/(unit_density*unit_length)
    egas0 = 1.d0/(rhd_gamma-1.d0)
    erad0 = const_rad_a*unit_temperature**4/unit_pressure
    if (mype==0) print *, 'E0_code=',erad0,' T0_K=',unit_temperature
  end subroutine initglobaldata_usr

  subroutine initial_conditions(ixI^L,ixO^L,w,x)
    use mod_global_parameters
    integer, intent(in) :: ixI^L, ixO^L
    double precision, intent(in) :: x(ixI^S,1:ndim)
    double precision, intent(inout) :: w(ixI^S,1:nw)
    double precision :: phase(ixI^S), cphase(ixI^S), sphase(ixI^S)
    double precision :: vparallel(ixI^S)
    phase(ixI^S) = k1*x(ixI^S,1)+k2*x(ixI^S,2)+k3*x(ixI^S,3)
    cphase(ixI^S) = cos(phase(ixI^S))
    sphase(ixI^S) = sin(phase(ixI^S))
    w(ixI^S,rho_) = 1.d0+amp*cphase(ixI^S)
    vparallel(ixI^S) = amp*(v_re*cphase(ixI^S)-v_im*sphase(ixI^S))
    w(ixI^S,mom(1)) = w(ixI^S,rho_)*vparallel(ixI^S)*k1/kmag
    w(ixI^S,mom(2)) = w(ixI^S,rho_)*vparallel(ixI^S)*k2/kmag
    w(ixI^S,mom(3)) = w(ixI^S,rho_)*vparallel(ixI^S)*k3/kmag
    w(ixI^S,e_) = egas0+amp*(eg_re*cphase(ixI^S)-eg_im*sphase(ixI^S)) &
                  +0.5d0*w(ixI^S,rho_)*vparallel(ixI^S)**2
    w(ixI^S,r_e) = erad0+amp*(er_re*cphase(ixI^S)-er_im*sphase(ixI^S))
  end subroutine initial_conditions
end module mod_usr
