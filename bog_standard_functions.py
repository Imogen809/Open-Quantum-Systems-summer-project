import numpy as np
import qutip as qt
from qutip import mesolve
import matplotlib.pyplot as plt


def map_param(alpha, omega_0, Gamma):
    """
    Defining the RC mapped parameters from the system - bath picture to the extended system - residula bath picture
    """
    for name, val in zip(["alpha", "omega_0", "Gamma"], [alpha, omega_0, Gamma]):
        if not isinstance(val, (int, float, np.number)):
            raise ValueError(f"{name} must be a real number.")
        if val <= 0:
            raise ValueError(f"{name} must be positive.")

    Omega = omega_0 # RC mapping peak position
    llambda = np.sqrt(alpha * omega_0 / 2) # RC mapped interaction strength between the ES and RB , here alpha is taken in units of pi
    gamma = Gamma / (2 * np.pi*omega_0) # RC mapped peak width

    return Omega, llambda, gamma


def Thermal_occupation(w, beta):
    """
    Thermal occupancy definition for independent spin boson model.
    """
    if not isinstance(w, (int, float, np.number)):
        raise ValueError("Input w must be a real number.")
    if w <= 0:
        raise ValueError("Input w must be positive.")
    if beta*w < 1e-9:
        raise ValueError("beta*w is too small")

    N = 1 / (np.exp(beta*w) - 1)

    return N


def spectral_density(gamma, w):
    """
    Defining spectral density in thr RC frame, where J is a function of the mode frequency w.
    """
    if not isinstance(w, (int, float, np.number)):
        raise ValueError("Input w must be a real number.")
    if w <= 0:
        raise ValueError("Input w must be positive.")

    J = gamma*w

    return J



