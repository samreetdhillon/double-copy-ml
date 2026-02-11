import numpy as np

def spinor_prod(i, j, momenta):
    """
    A simplified helper to simulate spinor brackets <ij> 
    based on the square root of Mandelstam s_ij.
    In a full simulation, we'd use complex-valued spinors.
    """
    s_ij = np.dot(momenta[i] + momenta[j], momenta[i] + momenta[j])
    # Note: <ij> is roughly sqrt(s_ij) up to a phase
    return np.sqrt(max(s_ij, 1e-9))

def calculate_parke_taylor(momenta, order):
    """
    Calculates the Parke-Taylor amplitude for a specific color ordering.
    order: e.g., [0, 1, 2, 3] for A(1,2,3,4)
    """
    n = len(order)
    # Using <12>^4 / (<12><23><34><41>) for MHV
    # We fix the numerator <1 2>^4 for simplicity in this example
    num = spinor_prod(order[0], order[1], momenta)**4
    
    den = 1.0
    for i in range(n):
        den *= spinor_prod(order[i], order[(i + 1) % n], momenta)
        
    return num / den

# Example generation logic
def generate_dataset(n_points=4, n_samples=5000):
    # This would loop, generate valid momenta, calculate A_n,
    # and check BCJ: s_24 A(1,2,4,3) = s_12 A(1,2,3,4)
    pass