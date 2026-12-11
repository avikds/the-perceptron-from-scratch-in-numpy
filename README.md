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

## Results

```
[1] a left mark on the 20 x 20 retina (32 of 400 S-points lit)
      ....................
      ....................
      ....................
      ....................
      ....................
      ....................
      ....................
      ....................
      ....................
      ....................
      ....................
      ....####............
      ....####............
      ....####............
      ....####............
      ....####............
      ....####............
      ....####............
      ....####............
      ....................

    4000 A-units, each with 10 excitatory and 5 inhibitory origin points, threshold 3
    P_a, the share of A-units switched on by random points lighting a proportion R of the retina:
      R = 0.05  measured 0.0081   formula 0.0091
      R = 0.1   measured 0.0454   formula 0.0458
      R = 0.2   measured 0.1615   formula 0.1621
      R = 0.3   measured 0.2829   formula 0.2829
      R = 0.5   measured 0.5011   formula 0.5000
    marks: P_a = 0.028 (formula at R = 0.08: 0.028)
    P_c between two left marks = 0.122, between a left and a right mark = 0.010
    the paper's condition P_c12 < P_a < P_c11 holds: True

[2] 300 A-units, 100 left marks but only 20 right marks in the learning series (10 machines)
    share of new marks answered correctly:   left    right
      alpha system, sum  discrimination     0.990   0.758
      alpha system, mean discrimination     0.990   0.771
      gamma system, sum  discrimination     0.991   0.930
      gamma system, mean discrimination     0.991   0.929
    total value of the two source-sets after training, alpha: 419 and 85
    total value of the two source-sets after training, gamma: 0 and 0

[3] learning curves, alpha system, sum discrimination (mean of 10 machines)
    reach = 1 - (1 - P_a)^(N_A / 2): the chance that a mark switches on at least one A-unit of the correct source-set
    P_g, new marks       n =       1      3     10     30    100    300    reach
      N_A = 10                 0.520  0.523  0.547  0.562  0.562  0.561    0.132
      N_A = 30                 0.518  0.538  0.602  0.635  0.643  0.644    0.346
      N_A = 100                0.549  0.636  0.762  0.823  0.848  0.846    0.757
      N_A = 300                0.625  0.787  0.916  0.961  0.968  0.970    0.986
      N_A = 1000               0.677  0.852  0.984  0.997  1.000  1.000    1.000
    P_r, the marks of the learning series
      N_A = 100                0.900  0.875  0.860  0.858  0.851  0.843
      N_A = 1000               1.000  1.000  1.000  1.000  1.000  1.000
    P_g, gamma system
      N_A = 100                0.546  0.675  0.814  0.895  0.919  0.924

[4] ideal environment: random points (R = 0.08), responses assigned arbitrarily, 1000 A-units (5 machines)
                         n =       1      3     10     30    100    300
      P_r (same stimuli)       1.000  1.000  1.000  0.945  0.764  0.598
      P_g (new stimuli)        0.503  0.497  0.506  0.491  0.488  0.500

[5] later work (not in the 1958 paper): error correction, 100 left + 100 right marks (10 machines)
                                   forced alpha   forced gamma   error correction, 10 passes
      N_A = 30   P_g (new marks)      0.607          0.738          0.755
                 P_r (same marks)     0.625                         0.759
      N_A = 100  P_g (new marks)      0.825          0.895          0.950
                 P_r (same marks)     0.820                         0.957
      N_A = 300  P_g (new marks)      0.932          0.972          0.997
                 P_r (same marks)     0.953                         1.000
```
