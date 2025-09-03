import numpy as np
import qutip as qt
from qutip import mesolve
import matplotlib.pyplot as plt
from All_functions_RCME import *

def convergence_test(tlist, initial_state, alpha, omega_0, Gamma, epsilon, delta, beta, tol, max_iter):
    M_RC_list_Z = []
    M_RC_list_X = []
    diff_Z_list = []
    diff_X_list = []
    
    prev_Z = None
    prev_X = None

    e = qt.basis(2, 0)  # Excited state of two level system
    g = qt.basis(2, 1)  # Ground state of two level system
    plus = (1 / np.sqrt(2)) * (e + g)
    minus = (1 / np.sqrt(2)) * (e - g)


    X = e * g.dag() + g * e.dag()  # X pauli matrix in the e,g basis
    Z = e * e.dag() - g * g.dag()  # Z pauli matrix in the e,g basis

    Omega, llambda, gamma = map_param(alpha, omega_0, Gamma)

    for M_RC in range(2, max_iter + 1):
        print('M_RC', M_RC)

        a, adag, A, I_S, I_RC, I_ES, X_ES, Z_ES, a_ES, adag_ES, A_ES = bases_and_operators(M_RC, X, Z)
        H_S, H_SxH_RC, H_RC, H_rc, H_ES, e_val, e_vec = Hamiltonians(Omega, llambda, epsilon, delta, Z_ES, X_ES, A_ES, I_S,a, adag)
        
        result, tlist, rho_ES  = main(tlist, H_rc, H_ES, Z_ES, X_ES, a, adag, initial_state, A_ES, beta, gamma)
        

        Z_exp = np.array(result.expect[0])
        X_exp = np.array(result.expect[1])

        M_RC_list_Z.append(Z_exp)
        M_RC_list_X.append(X_exp)


        if prev_Z is not None and prev_X is not None:
            diff_Z = np.max(np.abs(Z_exp - prev_Z))
            diff_X = np.max(np.abs(X_exp - prev_X))

            print('diff_Z', diff_Z)

            diff_Z_list.append(diff_Z)
            diff_X_list.append(diff_X)

            print(f"M_RC={M_RC}: ΔZ={diff_Z:.3e}, ΔX={diff_X:.3e}")

            if diff_Z < tol and diff_X < tol:
                print(f"Converged at M_RC={M_RC}")
                break

        prev_Z = Z_exp
        prev_X = X_exp

    return M_RC_list_Z, M_RC_list_X, diff_Z_list, diff_X_list, M_RC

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


def plots(diff_Z_list, diff_X_list):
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


