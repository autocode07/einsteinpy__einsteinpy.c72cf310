import astropy.units as u
import numpy as np

from einsteinpy import constant


@u.quantity_input(mass=u.kg)
def schwarzschild_radius(mass):
    """
    Schwarzschild radius is the radius defining the event horizon of a
    Schwarzschild black hole. It is characteristic radius associated with every
    quantity of mass.

    Parameters
    ----------
    mass : ~astropy.units.kg

    Returns
    -------
    r : ~astropy.units.m
        Schwarzschild radius for a given mass

    """
    M = mass.to(u.kg)
    num = 2 * constant.G * M
    deno = constant.c ** 2
    return num / deno


@u.quantity_input(mass=u.kg)
def time_velocity(pos_vec, vel_vec, mass):
    """
    Velocity of time calculated from einstein's equation.
    See http://www.physics.usu.edu/Wheeler/GenRel/Lectures/GRNotesDecSchwarzschildGeodesicsPost.pdf

    Parameters
    ----------
    pos_vector : ~numpy.array
        Vector with r, theta, phi components in SI units
    vel_vector : ~numpy.array
        Vector with velocities of r, theta, phi components in SI units
    mass : ~astropy.units.kg
        Mass of the body

    Returns
    -------
    ~astropy.units.one
        Velocity of time

    """
    # Extract position components
    r = pos_vec[0] * u.m
    theta = pos_vec[1] * u.rad
    
    # Extract velocity components
    dr_dt = vel_vec[0] * u.m / u.s
    dtheta_dt = vel_vec[1] * u.rad / u.s
    dphi_dt = vel_vec[2] * u.rad / u.s
    
    # Calculate Schwarzschild radius
    rs = schwarzschild_radius(mass)
    
    # Calculate the velocity of time using the Schwarzschild metric
    # dt/dτ = 1/√(1 - rs/r - (1/c²)[(dr/dt)² + r²(dθ/dt)² + r²sin²θ(dφ/dt)²])
    
    # Gravitational time dilation factor
    grav_factor = 1 - rs / r
    
    # Kinetic terms
    radial_term = (dr_dt / constant.c) ** 2
    angular_term = ((r * dtheta_dt) / constant.c) ** 2
    azimuthal_term = ((r * np.sin(theta) * dphi_dt) / constant.c) ** 2
    
    # Total kinetic contribution
    kinetic_terms = radial_term + angular_term + azimuthal_term
    
    # Calculate dt/dτ
    dt_dtau = 1 / np.sqrt(grav_factor - kinetic_terms)
    
    return dt_dtau.to(u.dimensionless_unscaled)
