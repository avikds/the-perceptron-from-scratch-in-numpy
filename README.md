# The Perceptron from Scratch in NumPy

The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain (Rosenblatt, 1958), rebuilt in NumPy. Build the paper's photoperceptron: a retina of sensory points, association units (A-units) wired to the retina at random with excitatory and inhibitory connections and a fixed threshold, and two response units that each listen to their own set of A-units. Compute the paper's two key quantities, the share of A-units a stimulus switches on and the overlap between the units switched on by two stimuli, and check them against your simulated machine. Write the paper's alpha and gamma reinforcement rules, which change one number per A-unit called its value, and the response rule that compares the values of the active units on each side. Then teach the machine to tell marks on the left of the retina from marks on the right, and reproduce the paper's learning curves: accuracy rises with the number of stimuli shown and its ceiling rises with the number of A-units. A last step compares the result with the error-correction rule that Rosenblatt published later.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** wire_a_units
- [x] **2.** a_activity
- [x] **3.** p_a_theory
- [x] **4.** overlap_p_c
- [x] **5.** reinforce_alpha
- [x] **6.** reinforce_gamma
- [x] **7.** response_signals
- [x] **8.** train_forced
- [x] **9.** p_correct
- [x] **10.** learning_curve
- [x] **11.** train_error_correction

---

Built on Deep-ML.
