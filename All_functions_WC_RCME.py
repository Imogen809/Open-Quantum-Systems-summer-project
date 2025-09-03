import numpy as np
import qutip as qt
from qutip import mesolve
import matplotlib.pyplot as plt
from bog_standard_functions import *
from scipy.signal import find_peaks

def WC_Hamiltonians(Omega, llambda, epsilon, omeg, delta, M_RC):
    """
    Defining extended system hamiltonian in terms of the system and reaction coordinate hamiltonians
    """
    _, _, _, _, _, _, a, adag, _, I_S, _, _, X_ES, Z_ES, _, _, A_ES = WC_variables(M_RC)
    mu = epsilon - omeg
    H_S_mu = mu/2 * Z_ES + delta/2 * X_ES # IBM model TLS hamiltonian
    H_S_eps = epsilon/2 * Z_ES + delta/2 * X_ES
    H_RC = Omega * qt.tensor(I_S, adag * a) # RC hamiltonian acting on full hilbert space

    H_SxH_RC = llambda * Z_ES * A_ES # interaction hamiltonian between TLS and RC

    H_ES_mu = H_S_mu + H_RC + H_SxH_RC # our extended system hamiltonian 
    H_ES_eps = H_S_eps + H_RC + H_SxH_RC
    H_rc = Omega * adag * a # RC hamiltonian in the RC hilbert space


    return H_RC, H_rc, H_ES_mu, H_ES_eps

def time_dependent_hamil(epsilon, Omega, delta, omeg, llambda, M_RC, t):

    e, g, _, _, _, _, a, adag, _, I_S, _, _, _, Z_ES, _, _, A_ES = WC_variables(M_RC)

    # In this case the driving hasn't began and so we are in the IBM with no coherence terms
    if t==0:
        H_S_t = epsilon/2 * Z_ES

    # Here the driving force has been turned on
    else: 
        H_S_t = epsilon/2 * Z_ES + delta/2 * ((1 + np.exp(1j*2*omeg*t))* qt.tensor(e*g.dag(), qt.qeye(M_RC)) + (1 + np.exp(-1j*2*omeg*t))*qt.tensor(g*e.dag(), qt.qeye(M_RC)))
    
    H_RC = Omega * qt.tensor(I_S, adag * a) # RC hamiltonian acting on full hilbert space

    H_SxH_RC = llambda * Z_ES * A_ES # interaction hamiltonian between TLS and RC
    H_ES_t = H_S_t + H_RC + H_SxH_RC # constructing full hamiltonian

    e_val, e_vec = H_ES_t.eigenstates()

    return H_ES_t, e_val, e_vec


def generalised_initial_state(rho_S_0, beta, H_rc, e_val, e_vec, chi):
    """
    This gives our projected initial state
    """
    rho_0 = 0
    rho_S = rho_S_0 * rho_S_0.dag()

    # Defining RC initial state, it is in a Gibbs state as we are assuming a large bath which doesn't change with time
    rho_RC = (-(beta) * H_rc).expm()  # H_RC is on both hilbert spaces, we want H_rc which is not tensored in our expenential in order to get the right dimension
    rho_RC = rho_RC / ((-beta * H_rc).expm()).tr()
    rho_ES = qt.tensor(rho_S, rho_RC)
    for val, vec in zip(e_val, e_vec):
    # Defining total ES initial state as a tensor product
        expo = np.exp(-1j *chi * val)
        proj = vec * vec.dag()
        rho_0 += expo * proj * rho_ES *proj

    return rho_0

def intial_state(rho_S_0, beta, H_rc):
    rho_S = rho_S_0 * rho_S_0.dag()
    # Defining RC initial state, it is in a Gibbs state as we are assuming a large bath which doesn't change with time
    rho_RC = (-(beta) * H_rc).expm()  # H_RC is on both hilbert spaces, we want H_rc which is not tensored in our expenential in order to get the right dimension
    rho_RC = rho_RC / ((-beta * H_rc).expm()).tr()
    initial_state = qt.tensor(rho_S, rho_RC)
    return initial_state


def WC_variables(M_RC):
    # Redfine variables with the tested M_RC
    e = qt.basis(2, 0)  # Excited state of two level system
    g = qt.basis(2, 1)  # Ground state of two level system
    plus = (1 / np.sqrt(2)) * (e + g)
    minus = (1 / np.sqrt(2)) * (e - g)


    X = e * g.dag() + g * e.dag()  # X pauli matrix in the e,g basis
    Z = e * e.dag() - g * g.dag()  # Z pauli matrix in the e,g basis

    a = qt.destroy(M_RC)
    adag = a.dag()  # Creation operator for the RC
    A = a + adag # Destruction operator for the RC

    I_S = qt.qeye(2)  # System identity matrix size 2
    I_RC = qt.qeye(M_RC)  # Reaction coordinate identity matrix size M_RC
    # Extended system identity product space with ES dimension 2M_RC
    I_ES = qt.tensor(I_S, I_RC)
            
    X_ES = qt.tensor(X, I_RC)
    Z_ES = qt.tensor(Z, I_RC)
    a_ES = qt.tensor(I_S, a)
    adag_ES = qt.tensor(I_S, adag)
    A_ES = qt.tensor(I_S, A)

    return e, g, plus, minus, X, Z, a, adag, A, I_S, I_RC, I_ES, X_ES, Z_ES, a_ES, adag_ES, A_ES
 
def WC_RCME(A_ES, gamma, H_ES_mu, beta, chi):
    """
    Defining the HC-RCME, the Liouvillian in the RC mapping which is generlaised to depend on counting parameter chi
    """

    A1 = 0
    A2 = 0
    A3 = 0
    A4 = 0

    A = A_ES

    e_val, e_vec = H_ES_mu.eigenstates()
    for m in range(len(e_val)): # Summing through eigenvalues n
       # print('n eigens made')
        for n in range(len(e_val)): #Summing through eigenstate values m
          #  print('m eigens made')
            lam_mn = e_val[m] - e_val[n]
            
            A_mn = (e_vec[m].dag()*A*e_vec[n])
       
            proj_mn = e_vec[m]*(e_vec[n]).dag()

            #print('definitions made')

            if lam_mn > 0:
                spec = spectral_density(gamma,lam_mn) # spectral density
                occ = Thermal_occupation(lam_mn,beta) # thermal occupancy number
                A1 += np.pi * A_mn * spec * occ * proj_mn
                A2 += np.pi * A_mn * spec * (1 + occ) * np.exp(1j * chi * lam_mn) * proj_mn
                A3 += np.pi * A_mn * spec * occ * np.exp(-1j * chi * lam_mn)  * proj_mn
                A4 += np.pi * A_mn * spec * (1 + occ) * proj_mn

            elif lam_mn < 0:
                lam_mn = -lam_mn                         
                spec = spectral_density(gamma,lam_mn) # spectral density
                occ = Thermal_occupation(lam_mn,beta) # thermal occupancy number
                A1 += np.pi * A_mn * spec * (1 + occ) * proj_mn
                A2 += np.pi * A_mn * spec * occ * np.exp(-1j * chi * lam_mn) * proj_mn
                A3 += np.pi * A_mn * spec * (1 + occ) * np.exp(1j * chi * lam_mn) * proj_mn 
                A4 += np.pi * A_mn * spec * occ * proj_mn

            elif lam_mn == 0:
                A1 += np.pi * A_mn * gamma/beta * proj_mn
                A2 += np.pi * A_mn * gamma/beta * proj_mn
                A3 += np.pi * A_mn * gamma/beta * proj_mn
                A4 += np.pi * A_mn * gamma/beta * proj_mn

            else:
                print('error in lam_mn value')



    L = -1*qt.spre(A @ A1) + qt.sprepost(A,A2) + qt.sprepost(A3,A) - qt.spost(A4 @ A) # dissipator term
    L += -1j * (qt.spost(H_ES_mu) - qt.spre(H_ES_mu)) # unitary term associated with contained system dynamics
    
    return L

def main_WC_RCME_t(tlist, M_RC, H_rc, H_ES_mu, rho_S_0, beta, gamma, epsilon, Omega, delta, omeg,  llambda, chi_list):
    """
    The main function which runs mesolve on the initial state for the HC-RCME and plots average coherence, magnetistation and number occupation.
    """
    _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, A_ES = WC_variables(M_RC)
    _, H_rc, H_ES_mu, _ = WC_Hamiltonians(Omega, llambda, epsilon, omeg, delta, M_RC)

    CF_t_list = []
    rho_t_list = []
    H_ES_t, e_val, e_vec = time_dependent_hamil(epsilon, Omega, delta, omeg, llambda, M_RC, t=0)

    for chi in chi_list:
        rho_ES = generalised_initial_state(rho_S_0, beta, H_rc, e_val, e_vec, chi)

        L = WC_RCME(A_ES, gamma, H_ES_mu, beta, chi) # Input eigenvalues into the master equation
        result = mesolve(L, rho_ES, tlist, e_ops = [],
                    options=qt.Options(atol=1e-9, rtol=1e-9, 
                                       nsteps=10000000, 
                                       progress_bar=True, store_states = True))
        
        
        rho_chi_tf = result.states[-1] # choosing state at a particular time to add to the chi list, values of chi are evaluated at the same time
        rho_t = result.states
        rho_t_list.append(rho_t)

        arg_t = (1j*chi*H_ES_t).expm()@rho_chi_tf
        CF_t = arg_t.tr()
        CF_t_list.append(CF_t)
    CF_t_list = np.array(CF_t_list)

    return CF_t_list, rho_t_list

def main_WC_RCME(tlist, M_RC, rho_S_0, beta, gamma, epsilon, Omega, delta, omeg, llambda, chi_list):
    """
    The main function which runs mesolve on the initial state for the HC-RCME and plots average coherence, magnetistation and number occupation.
    """

    CF_list = []
    rho_t_list = []
    _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, A_ES = WC_variables(M_RC)
    _, H_rc, H_ES_mu, H_ES_eps = WC_Hamiltonians(Omega, llambda, epsilon, omeg, delta, M_RC)

    _, e_val, e_vec = time_dependent_hamil(epsilon, Omega, delta, omeg, llambda, M_RC, t=0)

    for chi in chi_list:
        rho_ES = generalised_initial_state(rho_S_0, beta, H_rc, e_val, e_vec, chi)
        
        L = WC_RCME(A_ES, gamma, H_ES_mu, beta, chi) # Input eigenvalues into the master equation
        result = mesolve(L, rho_ES, tlist, e_ops = [],
                    options=qt.Options(atol=1e-9, rtol=1e-9, 
                                       nsteps=10000000, 
                                       progress_bar=True, store_states = True))

        
        rho_chi_tf = result.states[-1] # choosing state at a particular time to add to the chi list, values of chi are evaluated at the same time
        arg = (1j*chi*H_ES_eps).expm()@rho_chi_tf
        CF = arg.tr()
        CF_list.append(CF)


        rho_t = result.states
        rho_t_list.append(rho_t)

    CF_list = np.array(CF_list)
    return CF_list, rho_t_list


def WC_convergence_test(tlist, chi_list, rho_S_0, omeg, alpha, omega_0, Gamma, epsilon, delta, beta, tol, max_iter):
    prev_Z_list = None
    prev_X_list = None
    diff_Z_list = []
    diff_X_list = []    

    Omega, llambda, gamma = map_param(alpha, omega_0, Gamma)

    for M_RC in range(2, max_iter + 1):
        print('M_RC', M_RC)

        # Compute dynamics for current M_RC
        Z_exp_list, X_exp_list, _ = dynamics(
            tlist, rho_S_0, beta, Omega, llambda, epsilon, omeg, delta, gamma, M_RC
        )

        if prev_Z_list is not None and prev_X_list is not None:
            for Z_exp, X_exp, Z_prev, X_prev in zip(Z_exp_list, X_exp_list, prev_Z_list, prev_X_list):
                diff_Z = np.max(np.abs(Z_exp - Z_prev))
                diff_X = np.max(np.abs(X_exp - X_prev))
                diff_X_list.append(diff_X)
                diff_Z_list.append(diff_Z)

                print(f"M_RC={M_RC}: ΔZ={diff_Z:.3e}, ΔX={diff_X:.3e}")

                if diff_Z < tol and diff_X < tol:
                    print(f"Converged at M_RC={M_RC}")
                    return M_RC, diff_X_list, diff_Z_list

        prev_Z_list = Z_exp_list
        prev_X_list = X_exp_list

    # If loop completes without converging
    print(f"Did not converge within max_iter={max_iter}. Returning M_RC={max_iter}")
    return max_iter, diff_X_list, diff_Z_list

def make_total_lists(CF_list, CF_t_list, chi_list):
    CF_list_real = CF_list.real
    CF_list_imag = CF_list.imag

    total_CF_list_real = flip_even(CF_list_real)
    total_CF_list_imag = flip_odd(CF_list_imag)
    
    CF_t_list_real = CF_t_list.real
    CF_t_list_imag = CF_t_list.imag

    total_CF_t_list_real = flip_even(CF_t_list_real)
    total_CF_t_list_imag = flip_odd(CF_t_list_imag)

    total_chi_list = flip_odd(np.array(chi_list))

    return total_CF_list_real, total_CF_list_imag, total_CF_t_list_real, total_CF_t_list_imag, total_chi_list

def plot_CF(total_CF_list_real, total_CF_list_imag, total_CF_t_list_real, total_CF_t_list_imag, total_chi_list):
    """
    Plotting The Characteristsic functions as fucntions of time and chi in the rc and f regimes using the HC-RCME (the non-exact solation)
    """

    plt.plot(total_chi_list, total_CF_list_real, 'o-', label="RWA", color='blue')
    plt.plot(total_chi_list, total_CF_t_list_real, 'o-',  label="R(t)", color='orange')
    plt.xlabel("chi")
    plt.ylabel("CF real")
    plt.title("CF using the WC-RCME")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.plot(total_chi_list, total_CF_list_imag, 'o-', label="RWA", color='red')
    plt.plot(total_chi_list, total_CF_t_list_imag, 'o-', label="R(t)", color='orange')
    plt.xlabel("chi")
    plt.ylabel("CF imaginary")
    plt.title("CF using WC-RCME")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def delta_convergence(M_RC, x_list, H_ES, gamma, Omega, llambda, epsilon, omeg, beta, tlist, rho_S_0, tol):
    # Assume WC_variables returns required operators
    _, _, _, _, _, _, a, adag, _, _, _, _, _, _, _, _, A_ES = WC_variables(M_RC)

    prev_gradients = None
    grad_diff_list = []

    for delta in x_list:
        print('delta', delta)
        _, H_rc, H_ES_mu, H_ES_eps = WC_Hamiltonians(Omega, llambda, epsilon, omeg, delta, M_RC)
        e_val, e_vec = H_ES_eps.eigenstates()
        rho_ES = generalised_initial_state(rho_S_0, beta, H_rc, e_val, e_vec, delta)
        
        
        L = WC_RCME(A_ES, gamma, H_ES_mu, beta, delta)
        
        result = qt.mesolve(L, rho_ES, tlist, e_ops=[], 
                            options=qt.Options(atol=1e-9, rtol=1e-9, 
                                               nsteps=10000000, 
                                               progress_bar=True, 
                                               store_states=True))

        rho_delta_t = result.states
        gradients_list = []

        for rho in rho_delta_t:
            arg = (1j * H_ES * delta).expm()
            gradient = (arg * rho).tr() / delta
            gradients_list.append(gradient)

        if prev_gradients is not None:
            for grad, prev_grad in zip(gradients_list, prev_gradients):
                grad_diff = np.max(grad - prev_grad)
                grad_diff_list.append(grad_diff)

                if grad_diff < tol:
                    print(f'Converged at chi_delta = {delta}')
                    break

        prev_gradients = gradients_list

    return grad_diff_list, delta


def mean_work(chi_delta, beta, gamma, rho_S_0, tlist, Omega, llambda, epsilon, omeg, delta, M_RC):
    # Get Hamiltonians and operators
    _, H_rc, H_ES_mu, H_ES_eps = WC_Hamiltonians(Omega, llambda, epsilon, omeg, delta, M_RC)
    _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, A_ES = WC_variables(M_RC)
    H_ES_t, e_val, e_vec = time_dependent_hamil(epsilon, Omega, delta, omeg, llambda, M_RC, t=0)

    # Define projected initial state (after first measurement)
    rho_ES = generalised_initial_state(rho_S_0, beta, H_rc, e_val, e_vec, chi_delta)
    
    # Solve master equation
    L = WC_RCME(A_ES, gamma, H_ES_mu, beta, chi_delta)
    result = mesolve(L, rho_ES, tlist, e_ops=[], 
                     options=qt.Options(atol=1e-9, rtol=1e-9, nsteps=10000000, 
                                     progress_bar=True, store_states=True))

    # Set up lists
    mean_work_list_RWA = []
    mean_work_list_t = []

    # Precompute exponential operator
    arg = (1j * chi_delta * H_ES_eps).expm()
    
    # Loop over each time step's density matrix and calculate the mean work
    for rho_t, t in zip(result.states, tlist):

        H_ES_t, _, _ = time_dependent_hamil(epsilon, Omega, delta, omeg, llambda, M_RC, t)
        arg_t = (1j * chi_delta * H_ES_t).expm()
        arg_t = arg_t * rho_t
        CF = arg_t.tr()
        mean_work_list_t.append(CF.imag / chi_delta)

        arg_t = (1j * chi_delta * H_ES_eps).expm()
        arg_t = arg_t * rho_t
        CF = arg_t.tr()
        mean_work_list_RWA.append(CF.imag / chi_delta)

    return mean_work_list_RWA , mean_work_list_t

def plot_chi_delta_convergence(x_start, x_step, grad_diff_list):
    plt.plot(np.arange(x_start, x_start + x_step * len(grad_diff_list), x_step), grad_diff_list, 'o-', label="H_eps", color='blue')
    plt.xlabel("chi_delta")
    plt.ylabel("grad_diff")
    plt.title("Finite difference method in finding the expected work")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_M_RC_convergence(diff_Z_list, diff_X_list):

    dim = []
    for i in range(len(diff_Z_list)):
        dim.append(i + 2)
    plt.plot(dim, diff_Z_list, label="⟨Z⟩", color='blue')
    plt.xlabel("dimension")
    plt.ylabel("Difference in consecutive ⟨Z⟩ values") 
    plt.title("M_RC")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.plot(dim, diff_X_list, label="⟨X⟩", color='blue')
    plt.xlabel("dimension")
    plt.ylabel("Difference in consecutive ⟨X⟩ values") 
    plt.title("M_RC")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def work_plots(tlist, mean_work_list_t, mean_work_list_RWA):
    plt.plot(tlist, mean_work_list_t, '.-', label="R(t)", color='orange')
    plt.plot(tlist, mean_work_list_RWA, '.-', label="RWA", color='blue')
    plt.xlabel("Time(ps)")
    plt.ylabel("Mean work")
    plt.title("Mean Work Time Evolution")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ------------------------- FT and dynamics ---------------------------------

def dynamics(tlist, rho_S_0, beta, Omega, llambda, epsilon, omeg, delta, gamma, M_RC):
    """
    Dynamics are calculated for chi == 0. This is beacause the pauli matrices are only defined for chi = 0 regime. They lose meaning of excitiation and coherence when chi dependence is introduced.
    """
    _, _, _, _, _, _, a, adag, _, _, _, _, X_ES, Z_ES, _, _, A_ES = WC_variables(M_RC)
    _, H_rc, H_ES_mu, _ = WC_Hamiltonians(Omega, llambda, epsilon, omeg, delta, M_RC)

    rho_ES = intial_state(rho_S_0, beta, H_rc)

    num_op = qt.tensor(qt.qeye(2), adag * a) # Number operator definition for the occupation number of modes in the reaction coordinate
    exp_ops = [Z_ES, X_ES, num_op] # Defining operators we want to take measurements of

    L = WC_RCME(A_ES, gamma, H_ES_mu, beta, chi= 0) # Input eigenvalues into the master equation
    result = mesolve(L, rho_ES, tlist, e_ops = exp_ops,
                    options=qt.Options(atol=1e-9, rtol=1e-9, 
                                       nsteps=10000000, 
                                       progress_bar=True, store_states = True))
        
    Z_exp = result.expect[0] # Average 'magnetisation'
    X_exp = result.expect[1] # Average coherence
    num_exp = result.expect[2] # Expectation number 

    return Z_exp, X_exp, num_exp

def flip_even(array):
    """
    Takes a list of values of f(x) starting at x = 0 and flips them over the y axis to get a mirror refelction
    Real functions have a symmetric FT
    """
    # remove the 0th point
    new_arr = array[1:]

    # reverse the array 
    flipped = new_arr[::-1]

    # Attatch to the previous array, at the bottom 
    total_array = []
    for val in flipped:
        total_array.append(val)

    for val in array:
        total_array.append(val)

    total_array = np.array(total_array)

    return total_array

def flip_odd(array):
    """
    Flipps function in the y axis about y = 0 such that the resulting function is odd
    """
    new_arr = array[1:]

    # reverse the array 
    flipped = new_arr[::-1]

    # Attatch to the previous array, at the bottom 
    total_array = []
    for val in flipped:
        total_array.append(-1*val)

    for val in array:
        total_array.append(val)

    total_array = np.array(total_array)

    return total_array

def fourier_transform(t_step, num_exp, conversion):
    """
    Computes and plots the FFT of an observable.
    Automatically truncates after bumps (peaks) flatten out and applies a frequency cutoff.
    """
    # 1. FFT and frequency axis
    fft_result = np.fft.fft(num_exp)
    freqs = np.fft.fftfreq(len(num_exp), t_step)
    

    # Shift so negative freqs come first
    fft_result_shifted = np.fft.fftshift(fft_result)
    freqs_shifted = np.fft.fftshift(freqs)
    amplitudes = np.abs(fft_result_shifted)


    # 2. Convert frequency units
    freqs *= 2 * np.pi / conversion

    return freqs_shifted, amplitudes

def plot_FT(freqs_to_plot, amplitudes_to_plot):

    plt.figure(figsize=(8, 4))
    plt.plot(freqs_to_plot, amplitudes_to_plot, '.-', label='Amplitude')
    plt.title(f"FFT")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def exp_plots(Z_exp, X_exp, num_exp, tlist):
    """
    Plots time evolution of ⟨X⟩, ⟨Z⟩, and ⟨n⟩ centered by subtracting their final value.
    """
    # ⟨X⟩
    plt.plot(tlist, X_exp, label="⟨X⟩ - ⟨X⟩∞", color='blue')
    plt.xlabel("Time")
    plt.ylabel("Centered Coherence")
    plt.title("Time Evolution of ⟨X⟩ (centered)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ⟨Z⟩
    plt.plot(tlist, Z_exp, label="⟨Z⟩ - ⟨Z⟩∞", color='green')
    plt.xlabel("Time")
    plt.ylabel("Magnetisation")
    plt.title("Time Evolution of ⟨Z⟩ (centered)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ⟨n⟩
    plt.plot(tlist, num_exp, label="⟨n⟩ - ⟨n⟩∞", color='red')
    plt.xlabel("Time")
    plt.ylabel("RC average occupation")
    plt.title("Time Evolution of ⟨n⟩ (centered)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
