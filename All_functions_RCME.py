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


def bases_and_operators(M_RC, X, Z):
    """
    e, g, plus, minus states defined here along with pauli, raising and lowering operators acting on the appropriate spaces

    """

    # Definition of annihilation and creation operators on the RC
    a = qt.destroy(M_RC) # Annihilation operator 
    adag = a.dag()  # Creation operator
    A = a + adag 

    # Identity definitions for appropriate Hilbert space dimensionality
    I_S = qt.qeye(2)  # System identity matrix size 2
    I_RC = qt.qeye(M_RC)  # Reaction coordinate identity matrix size M_RC
    # Extended system identity product space with ES dimension 2M_RC
    I_ES = qt.tensor(I_S, I_RC)
    
    # Definition of operators in the correct hilbert spaces
    X_ES = qt.tensor(X, I_RC)
    Z_ES = qt.tensor(Z, I_RC)
    a_ES = qt.tensor(I_S, a)
    adag_ES = qt.tensor(I_S, adag)
    A_ES = qt.tensor(I_S, A)

    return a, adag, A, I_S, I_RC, I_ES, X_ES, Z_ES, a_ES, adag_ES, A_ES



def Hamiltonians(Omega, llambda, epsilon, delta, Z_ES, X_ES, A_ES, I_S,a, adag):
    """
    Defining extended system hamiltonian in terms of the system and reaction coordinate hamiltonians
    """
    H_S = epsilon/2 * Z_ES + delta * X_ES # IBM model TLS hamiltonian
    H_RC = Omega * qt.tensor(I_S, adag * a) # RC hamiltonian acting on full hilbert space
    H_SxH_RC = llambda * Z_ES * A_ES # interaction hamiltonian between TLS and RC
    H_ES = H_S + H_RC + H_SxH_RC # our extended system hamiltonian 
    H_rc = Omega * adag * a # RC hamiltonian in the RC hilbert space
    e_val, e_vec = H_ES.eigenstates() # Retreive extended system eigenvalues and eigenstates



    return H_S, H_SxH_RC, H_RC, H_rc, H_ES, e_val, e_vec


def Liouvillian(e_val, e_vec, A_ES, gamma, H_ES, beta):
    """
    Defining the Liouvillian for solving in the reaction cooridinate mapping, we define the RCME here
    """
    R1 = []
    R2 = []
    A = A_ES  # we need a matrix of this size in order to take an inner product

    for n in range(len(e_val)): # Summing through eigenvalues n
        val_n = e_val[n] 
        vec_n = e_vec[n]
        for m in range(len(e_val)): #Summing through eigenstate values m
            val_m = e_val[m]
            vec_m = e_vec[m]

            lam_mn = val_m - val_n
            A_mn = (vec_m.dag()*A*vec_n)
            outer_product = vec_m*vec_n.dag()

            if lam_mn == 0:
                R1.append((np.pi*A_mn*gamma/beta)*outer_product)
                R2.append((np.pi*A_mn*gamma/beta)*outer_product)

            elif lam_mn > 0:
                J = spectral_density(gamma, lam_mn)
                N = Thermal_occupation(lam_mn, beta)
                R1.append((np.pi*A_mn*J*N*outer_product))
                R2.append((np.pi*A_mn*J*(1+N)*outer_product))

            elif lam_mn < 0:
                lam_mn = -lam_mn
                J = spectral_density(gamma, lam_mn)
                N = Thermal_occupation(lam_mn, beta)
                R2.append((np.pi*A_mn*J*N*outer_product))
                R1.append((np.pi*A_mn*J*(1+N)*outer_product))

            else:
                print('error in lam_mn value')

    R1_tot = sum(R1)
    R2_tot = sum(R2)

    L = (-qt.spost(A * R1_tot) + qt.sprepost(R1_tot, A) +
         qt.sprepost(A, R2_tot) - qt.spre(R2_tot * A) -
         1j*(qt.spost(H_ES) - qt.spre(H_ES)))

    return L




def main(tlist, H_rc, H_ES, Z_ES, X_ES, a, adag, initial_state, A_ES, beta, gamma):
    """
    Compuation of the state of the extended system at different times (tlist) using mesolve 
    """
    # Defining system initial state
    rho_S = initial_state * initial_state.dag()

    # Defining RC initial state, it is in a Gibbs state as we are assuming a large bath which doesn't change with time
    rho_RC = (-beta * H_rc).expm()  # H_RC is on both hilbert spaces, we want H_rc which is not tensored in our expenential in order to get the right dimension
    rho_RC = rho_RC / rho_RC.tr()

    # Defining total ES initial state as a tensor product
    rho_ES = qt.tensor(rho_S, rho_RC)

    print('intial state defined')
    e_val, e_vec = H_ES.eigenstates()

    print('eigenstates found')
    L = Liouvillian(e_val, e_vec, A_ES, gamma, H_ES, beta) # Input eigenvalues into the master equation
    print('L found')
    num_op = qt.tensor(qt.qeye(2), adag * a) # Number operator definition for the occupation number of modes in the reaction coordinate
    exp_ops = [Z_ES, X_ES, num_op] # Defining operators we want to take measurements of


    result = mesolve(L, rho_ES, tlist, e_ops = exp_ops,
                    options=qt.Options(atol=1e-9, rtol=1e-9, 
                                       nsteps=10000000, 
                                       progress_bar=True))
    
    Z_exp = np.array(result.expect[0]) # Average 'magnetisation'
    X_exp = np.array(result.expect[1]) # Average coherence
    num_exp = np.array(result.expect[2]) # Expectation number 

    return Z_exp, X_exp, num_exp
    




def variables(alpha, omega_0, Gamma, delta, epsilon, X, Z, M_RC):
    Omega, llambda, gamma = map_param(alpha, omega_0, Gamma)
    # Redfine variables with the tested M_RC
    a = qt.destroy(M_RC)
    adag = a.dag()  # Creation operator for the RC
    A = a + adag

    I_S = qt.qeye(2)  # System identity matrix size 2
    I_RC = qt.qeye(M_RC)  # Reaction coordinate identity matrix size M_RC
    # Extended system identity product space with ES dimension 2M_RC
    I_ES = qt.tensor(I_S, I_RC)
            
    X_ES = qt.tensor(X, I_RC)
    Z_ES = qt.tensor(Z, I_RC)
    a_ES = qt.tensor(I_S, a)
    adag_ES = qt.tensor(I_S, adag)
    A_ES = qt.tensor(I_S, A)

    H_S = epsilon/2 * Z_ES + delta/2 * X_ES
    H_SxH_RC = llambda * Z_ES * A_ES
    H_RC = Omega * qt.tensor(I_S, adag * a)
    H_rc = Omega * adag*a
    H_ES = H_S + H_SxH_RC + H_RC
    e_val, e_vec = H_ES.eigenstates()

    return a, adag, A, I_S, I_RC, I_ES, X_ES, Z_ES, a_ES, adag_ES, A_ES, H_S, H_RC, H_rc, H_ES, e_val, e_vec, M_RC



   


