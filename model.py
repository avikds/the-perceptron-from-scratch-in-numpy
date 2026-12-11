"""
The Perceptron from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - wire_a_units
import numpy as np

def wire_a_units(n_a, n_s, x, y, rng):
    """
    Randomly wire association units (A-units) to retinal sensory points.

    Each A-unit receives exactly:
        - x excitatory connections (+1)
        - y inhibitory connections (-1)

    Connections are selected uniformly at random without replacement.

    Parameters
    ----------
    n_a : int
        Number of association units.
    n_s : int
        Number of sensory points on the retina.
    x : int
        Number of excitatory connections per A-unit.
    y : int
        Number of inhibitory connections per A-unit.
    rng : numpy.random.Generator
        Random number generator used for sampling.

    Returns
    -------
    numpy.ndarray
        Integer array of shape (n_a, n_s), where:
        +1 represents an excitatory connection,
        -1 represents an inhibitory connection,
         0 represents no connection.
    """
    # Initialize the connection matrix with zeros.
    C = np.zeros((n_a, n_s), dtype=int)

    # Wire each A-unit independently.
    for j in range(n_a):
        # Select x + y distinct sensory points without replacement.
        origins = rng.choice(n_s, size=x + y, replace=False)

        # Assign excitatory connections to the first x selected points.
        C[j, origins[:x]] = 1

        # Assign inhibitory connections to the remaining y points.
        C[j, origins[x:]] = -1

    return C

