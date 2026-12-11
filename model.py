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

# Step 2 - a_activity
def a_activity(C, stimuli, theta):
    """
    Determine which association units (A-units) fire for each stimulus.

    An A-unit fires when the number of its active excitatory
    connections minus its active inhibitory connections is
    greater than or equal to the threshold.

    Parameters
    ----------
    C : numpy.ndarray
        Wiring matrix of shape (n_a, n_s).
        +1 represents excitatory connections,
        -1 represents inhibitory connections,
         0 represents no connection.

    stimuli : numpy.ndarray
        Binary stimulus array of shape (n, n_s), where 1
        represents a lit sensory point and 0 represents a dark one.
        A single stimulus of shape (n_s,) is also accepted.

    theta : int or float
        Activation threshold for the A-units.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape (n, n_a).
        True indicates that an A-unit fires for a stimulus.
    """
    # Convert a single stimulus into a 2D array if necessary.
    stimuli = np.atleast_2d(stimuli)

    # Calculate the net input received by every A-unit.
    # Excitatory connections contribute positively,
    # while inhibitory connections contribute negatively.
    net_input = stimuli @ C.T

    # An A-unit fires when its net input meets or exceeds theta.
    return net_input >= theta

# Step 3 - p_a_theory
import math


def p_a_theory(R, x, y, theta):
    """
    Calculate the theoretical probability that an A-unit fires.

    The number of lit excitatory points follows a binomial
    distribution with x trials and probability R. Similarly,
    the number of lit inhibitory points follows an independent
    binomial distribution with y trials and probability R.

    An A-unit fires when e - i >= theta.

    Parameters
    ----------
    R : float
        Probability that a sensory point is lit (between 0 and 1).
    x : int
        Number of excitatory connections.
    y : int
        Number of inhibitory connections.
    theta : int
        Activation threshold.

    Returns
    -------
    float
        The probability that an A-unit fires.
    """
    probability = 0.0

    # Iterate over all possible numbers of lit excitatory points.
    for e in range(x + 1):
        p_e = (
            math.comb(x, e)
            * R**e
            * (1 - R)**(x - e)
        )

        # Iterate over all possible numbers of lit inhibitory points.
        for i in range(y + 1):
            # Include only combinations satisfying the firing threshold.
            if e - i >= theta:
                p_i = (
                    math.comb(y, i)
                    * R**i
                    * (1 - R)**(y - i)
                )

                # Add the joint probability of this combination.
                probability += p_e * p_i

    return float(probability)

# Step 4 - overlap_p_c
def overlap_p_c(A_first, A_second):
    """
    Calculate the measured overlap probability (P_c) between
    two groups of stimuli based on their A-unit activity.

    For every pair of stimuli, count the A-units that respond
    to the first stimulus and determine how many of those also
    respond to the second stimulus.

    Parameters
    ----------
    A_first : numpy.ndarray
        Boolean or binary activity array of shape (n1, n_a)
        representing A-unit activity for the first stimulus group.

    A_second : numpy.ndarray
        Boolean or binary activity array of shape (n2, n_a)
        representing A-unit activity for the second stimulus group.

    Returns
    -------
    float
        The fraction of A-units active for the first stimulus
        that are also active for the second stimulus, averaged
        over all possible stimulus pairs.
        Returns 0.0 if no A-unit responds to the first group.
    """
    # Convert inputs to boolean arrays.
    A_first = np.asarray(A_first, dtype=bool)
    A_second = np.asarray(A_second, dtype=bool)

    # Count how many stimuli activate each A-unit in both groups.
    first_counts = np.sum(A_first, axis=0)
    second_counts = np.sum(A_second, axis=0)

    # Count the total cases where an A-unit responds to both stimuli.
    both = np.sum(first_counts * second_counts)

    # Count all cases where an A-unit responds to a first-group stimulus.
    first = np.sum(first_counts) * A_second.shape[0]

    # Avoid division by zero when no A-unit responds to the first group.
    if first == 0:
        return 0.0

    # Return the overlap probability as a Python float.
    return float(both / first)

# Step 5 - reinforce_alpha
def reinforce_alpha(V, active, source, r):
    """
    Apply one reinforcement cycle of Rosenblatt's alpha system.

    Active A-units belonging to the source-set of the dominant
    response unit gain one unit of value. All other values
    remain unchanged.

    Parameters
    ----------
    V : numpy.ndarray
        Float array of shape (n_a,) containing the current
        values of all A-units.
    active : numpy.ndarray
        Boolean array of shape (n_a,) indicating which A-units
        are active for the current stimulus.
    source : numpy.ndarray
        Integer array of shape (n_a,) specifying the response
        unit associated with each A-unit.
    r : int
        Index of the dominant response unit.

    Returns
    -------
    numpy.ndarray
        A new float array containing the updated A-unit values.
        The original V array is not modified.
    """
    # Create a copy to preserve the original values.
    new_V = np.array(V, dtype=float, copy=True)

    # Identify active A-units belonging to the dominant response unit.
    reinforced = active & (source == r)

    # Increase the value of each qualifying A-unit by one.
    new_V[reinforced] += 1.0

    return new_V

# Step 6 - reinforce_gamma
def reinforce_gamma(V, active, source, r):
    """
    Apply one reinforcement cycle of Rosenblatt's gamma system.

    Active A-units belonging to the source-set of response unit r
    gain one unit of value. Inactive A-units in the same source-set
    share the total cost equally.

    The total value of the selected source-set remains unchanged.

    Parameters
    ----------
    V : numpy.ndarray
        Float array of shape (n_a,) containing the current
        values of all A-units.
    active : numpy.ndarray
        Boolean array of shape (n_a,) indicating which A-units
        are active for the current stimulus.
    source : numpy.ndarray
        Integer array of shape (n_a,) specifying the response
        unit associated with each A-unit.
    r : int
        Index of the dominant response unit.

    Returns
    -------
    numpy.ndarray
        A new float array containing the updated A-unit values.
        The original V array is not modified.
    """
    # Create a copy so that the original values remain unchanged.
    new_V = np.array(V, dtype=float, copy=True)

    # Identify all A-units belonging to the selected source-set.
    source_mask = source == r

    # Identify active and inactive A-units within this source-set.
    active_mask = source_mask & active
    inactive_mask = source_mask & ~active

    # Count the total and active A-units in the source-set.
    N_Ar = np.count_nonzero(source_mask)
    N_ar = np.count_nonzero(active_mask)

    # Count the inactive A-units in the source-set.
    N_inactive = N_Ar - N_ar

    # Reinforcement requires both active and inactive units.
    # If either group is empty, no value changes.
    if N_ar == 0 or N_inactive == 0:
        return new_V

    # Each active A-unit gains one unit of value.
    new_V[active_mask] += 1.0

    # Each inactive A-unit pays an equal share of the total gain.
    cost_per_unit = N_ar / N_inactive
    new_V[inactive_mask] -= cost_per_unit

    return new_V

# Step 7 - response_signals
def response_signals(V, A, source, system="sum"):
    """
    Calculate the signals received by the two response units.

    Each response unit receives contributions only from its
    active A-units, determined by the source array.

    Parameters
    ----------
    V : numpy.ndarray
        Float array of shape (n_a,) containing the values
        assigned to all A-units.

    A : numpy.ndarray
        Boolean or binary activity array of shape (n, n_a).
        A single stimulus of shape (n_a,) is also accepted.

    source : numpy.ndarray
        Integer array of shape (n_a,), where each entry
        identifies the response unit (0 or 1) associated
        with the corresponding A-unit.

    system : str, optional
        Calculation method:
        "sum"  - Sum of the values of active A-units.
        "mean" - Mean of the values of active A-units.
        Defaults to "sum".

    Returns
    -------
    numpy.ndarray
        Float array of shape (n, 2), containing the signal
        received by each response unit for every stimulus.

    Raises
    ------
    ValueError
        If system is neither "sum" nor "mean".
    """
    # Validate the requested calculation method.
    if system not in ("sum", "mean"):
        raise ValueError("system must be either 'sum' or 'mean'.")

    # Convert inputs to appropriate NumPy array formats.
    V = np.asarray(V, dtype=float)
    A = np.atleast_2d(np.asarray(A, dtype=bool))
    source = np.asarray(source)

    # Initialize the response signal array.
    n = A.shape[0]
    signals = np.zeros((n, 2), dtype=float)

    # Calculate the signal received by each response unit.
    for r in range(2):
        # Identify A-units belonging to the current response unit.
        source_mask = source == r

        # Identify active A-units belonging to this source-set.
        active_mask = A[:, source_mask]

        # Retrieve the values of the corresponding A-units.
        active_values = V[source_mask]

        # Calculate the total value contributed by active units.
        total = np.sum(active_mask * active_values, axis=1)

        if system == "sum":
            # Use the total value as the response signal.
            signals[:, r] = total

        else:
            # Count the active A-units for each stimulus.
            count = np.sum(active_mask, axis=1)

            # Calculate the mean, returning 0.0 when none are active.
            signals[:, r] = np.divide(
                total,
                count,
                out=np.zeros(n, dtype=float),
                where=count > 0
            )

    return signals

# Step 8 - train_forced
def train_forced(A, labels, source, rule="alpha"):
    """
    Train the photoperceptron using forced responses.

    The machine starts with all A-unit values set to zero.
    Each stimulus is presented sequentially, and the correct
    response is forced by the experimenter. The corresponding
    reinforcement rule updates the A-unit values.

    Parameters
    ----------
    A : numpy.ndarray
        Boolean activity array of shape (n, n_a), representing
        the A-unit activity for each training stimulus.

    labels : numpy.ndarray
        Integer array of shape (n,), containing the forced
        correct response (0 or 1) for each stimulus.

    source : numpy.ndarray
        Integer array of shape (n_a,), assigning each A-unit
        to its corresponding response unit.

    rule : str, optional
        Reinforcement system to use:
        "alpha" - Rosenblatt's alpha reinforcement system.
        "gamma" - Rosenblatt's gamma reinforcement system.
        Defaults to "alpha".

    Returns
    -------
    numpy.ndarray
        Float array of shape (n_a,) containing the final
        reinforced values of all A-units.

    Raises
    ------
    ValueError
        If the specified reinforcement rule is invalid.
    """
    # Validate the reinforcement rule.
    if rule not in ("alpha", "gamma"):
        raise ValueError("rule must be either 'alpha' or 'gamma'.")

    # Ensure the inputs are NumPy arrays.
    A = np.asarray(A, dtype=bool)
    labels = np.asarray(labels)
    source = np.asarray(source)

    # Initialize all A-unit values to zero.
    V = np.zeros(A.shape[1], dtype=float)

    # Present each training stimulus sequentially.
    for k in range(len(A)):
        # Get the activity pattern and forced correct response.
        active = A[k]
        r = labels[k]

        # Apply the selected reinforcement rule.
        if rule == "alpha":
            V = reinforce_alpha(V, active, source, r)
        else:
            V = reinforce_gamma(V, active, source, r)

    return V

# Step 9 - p_correct
def p_correct(V, A, labels, source, system="sum"):
    """
    Evaluate the classification performance of a frozen photoperceptron.

    For each stimulus, compare the signal received by the correct
    response unit with the signal received by the other response unit.

    A correct preference scores 1.0, an exact tie scores 0.5,
    and an incorrect preference scores 0.0.

    Parameters
    ----------
    V : numpy.ndarray
        Float array of shape (n_a,) containing the values
        assigned to all A-units. These values remain unchanged.

    A : numpy.ndarray
        Boolean or binary activity array of shape (n, n_a).
        A single stimulus of shape (n_a,) is also accepted.

    labels : numpy.ndarray
        Integer array of shape (n,) containing the correct
        response for each stimulus (0 or 1).

    source : numpy.ndarray
        Integer array of shape (n_a,) assigning each A-unit
        to its corresponding response unit.

    system : str, optional
        Response signal calculation method:
        "sum"  - Sum of active A-unit values.
        "mean" - Mean of active A-unit values.
        Defaults to "sum".

    Returns
    -------
    float
        Mean classification score across all test stimuli.
    """
    # Calculate the signals received by both response units.
    signals = response_signals(V, A, source, system=system)

    # Convert labels into a NumPy array.
    labels = np.asarray(labels, dtype=int)

    # Handle an empty test set.
    if len(labels) == 0:
        return 0.0

    # Generate indices for all stimuli.
    stimulus_indices = np.arange(len(labels))

    # Extract the signal of the correct response unit.
    correct_signals = signals[stimulus_indices, labels]

    # Extract the signal of the competing response unit.
    other_signals = signals[stimulus_indices, 1 - labels]

    # Assign scores based on the comparison of both signals.
    scores = np.where(
        correct_signals > other_signals,
        1.0,
        np.where(correct_signals == other_signals, 0.5, 0.0)
    )

    # Return the mean classification score as a Python float.
    return float(np.mean(scores))

# Step 10 - learning_curve
def learning_curve(n_a, n_list, rule="alpha", system="sum", n_nets=5, seed=0):
    """
    Reproduce Rosenblatt's learning experiment for left- and right-side marks.

    For each independent machine, randomly wire the A-units to the
    retina, generate a fixed test set, and train the machine using
    different numbers of left- and right-side training stimuli.

    Measure the proportion of correct responses on both the training
    stimuli (p_r) and the previously unseen test stimuli (p_g).

    Parameters
    ----------
    n_a : int
        Number of association units (A-units) in each machine.

    n_list : iterable of int
        Numbers of left-side and right-side training stimuli to test.
        Each value n represents n left marks and n right marks.

    rule : str, optional
        Reinforcement system to use:
        "alpha" or "gamma".
        Defaults to "alpha".

    system : str, optional
        Response signal calculation method:
        "sum" or "mean".
        Defaults to "sum".

    n_nets : int, optional
        Number of independent machines to simulate.
        Defaults to 5.

    seed : int, optional
        Base random seed. Machine m uses seed + m.
        Defaults to 0.

    Returns
    -------
    dict
        Dictionary containing three lists:
        "n"   : Number of training stimuli per class.
        "p_r" : Mean training accuracy across all machines.
        "p_g" : Mean test accuracy across all machines.
    """
    # Convert the training sizes to Python integers.
    n_values = [int(n) for n in n_list]

    # Initialize arrays to accumulate accuracy across machines.
    p_r_sum = np.zeros(len(n_values), dtype=float)
    p_g_sum = np.zeros(len(n_values), dtype=float)

    # Simulate multiple independent photoperceptron machines.
    for m in range(n_nets):

        # Create a reproducible random number generator for this machine.
        rng = np.random.default_rng(seed + m)

        # Step 1: Randomly wire the A-units to the retina.
        C = wire_a_units(n_a, 400, 10, 5, rng)

        # Set the activation threshold.
        theta = 3

        # Assign alternating A-units to response units 0 and 1.
        source = np.arange(n_a) % 2

        # Step 2: Generate a fixed test dataset for this machine.
        test_left = make_marks(200, 0, rng)
        test_right = make_marks(200, 1, rng)

        # Combine the left and right test stimuli.
        test_stimuli = np.concatenate(
            [test_left, test_right],
            axis=0
        )

        # Assign the correct response labels.
        test_labels = np.concatenate([
            np.zeros(200, dtype=int),
            np.ones(200, dtype=int)
        ])

        # Calculate the A-unit activity for the test dataset.
        A_test = a_activity(C, test_stimuli, theta)

        # Step 3: Evaluate each requested training-set size.
        for idx, n in enumerate(n_values):

            # Generate fresh training stimuli for both classes.
            train_left = make_marks(n, 0, rng)
            train_right = make_marks(n, 1, rng)

            # Combine the training stimuli.
            train_stimuli = np.concatenate(
                [train_left, train_right],
                axis=0
            )

            # Create the corresponding response labels.
            train_labels = np.concatenate([
                np.zeros(n, dtype=int),
                np.ones(n, dtype=int)
            ])

            # Calculate A-unit activity for the training stimuli.
            A_train = a_activity(C, train_stimuli, theta)

            # Train the machine using the selected reinforcement rule.
            V = train_forced(
                A_train,
                train_labels,
                source,
                rule=rule
            )

            # Measure accuracy on the training stimuli.
            p_r = p_correct(
                V,
                A_train,
                train_labels,
                source,
                system=system
            )

            # Measure accuracy on the unseen test stimuli.
            p_g = p_correct(
                V,
                A_test,
                test_labels,
                source,
                system=system
            )

            # Accumulate accuracy for averaging across machines.
            p_r_sum[idx] += p_r
            p_g_sum[idx] += p_g

    # Calculate mean accuracy across all independent machines.
    p_r_mean = p_r_sum / n_nets
    p_g_mean = p_g_sum / n_nets

    # Return the learning curve results.
    return {
        "n": n_values,
        "p_r": p_r_mean.tolist(),
        "p_g": p_g_mean.tolist()
    }

# Step 11 - train_error_correction
def train_error_correction(A, labels, source, epochs=1):
    """
    Train the photoperceptron using Rosenblatt's later
    error-correction learning procedure.

    The machine starts with all A-unit values initialized to zero.
    During each epoch, stimuli are processed sequentially.

    If the correct response signal is not strictly greater than
    the competing response signal, a mistake is recorded and the
    active A-units of the correct response-set are reinforced,
    while the active A-units of the other response-set are penalized.

    Parameters
    ----------
    A : numpy.ndarray
        Boolean activity array of shape (n, n_a), representing
        the A-unit activity for each training stimulus.

    labels : numpy.ndarray
        Integer array of shape (n,), containing the correct
        response for each stimulus (0 or 1).

    source : numpy.ndarray
        Integer array of shape (n_a,), assigning each A-unit
        to response unit 0 or 1.

    epochs : int, optional
        Number of complete passes over the training stimuli.
        Defaults to 1.

    Returns
    -------
    tuple
        V : numpy.ndarray
            Float array of shape (n_a,) containing the final
            values of all A-units.

        mistakes : list
            Python list containing the number of mistakes
            made during each epoch.
    """
    # Convert inputs to NumPy arrays.
    A = np.asarray(A, dtype=bool)
    labels = np.asarray(labels, dtype=int)
    source = np.asarray(source, dtype=int)

    # Initialize all A-unit values to zero.
    V = np.zeros(A.shape[1], dtype=float)

    # Store the number of mistakes made during each epoch.
    mistakes = []

    # Perform the specified number of training passes.
    for _ in range(epochs):
        epoch_mistakes = 0

        # Process each training stimulus in its original order.
        for k in range(len(A)):
            active = A[k]
            correct_response = labels[k]
            other_response = 1 - correct_response

            # Calculate the sum signals received by both response units.
            signal_correct = np.sum(
                V[active & (source == correct_response)]
            )

            signal_other = np.sum(
                V[active & (source == other_response)]
            )

            # Reinforce the machine only when it makes a mistake or a tie.
            if signal_correct <= signal_other:
                epoch_mistakes += 1

                # Reinforce active A-units belonging to the correct response.
                V[active & (source == correct_response)] += 1.0

                # Penalize active A-units belonging to the other response.
                V[active & (source == other_response)] -= 1.0

        # Record the total mistakes made during this epoch.
        mistakes.append(int(epoch_mistakes))

    return V, mistakes

