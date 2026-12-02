# Experiment 1 design · 051-06

S1 and S2 share the frozen target, terminal gripper pose, and peg geometry. The terminal distance is 0.436 m. The active gripper ends at (0.4348241024, 0.032, 0.250, 0.34, 1.10, 0). Peg axes are parallel to y, with half-length 0.30 m and radius 0.02 m. The x–z centers are (0.1042240307, 0.3113890428) and (0.3405185541, 0.1885811300) m.

S1 uses the light-left-contact start, option (b). It is exempt from the first 30 contact-free steps. The starting checkpoint is reached from the stress-free straight rod by continuation with both pegs. The preparation route ends at the S1 start and is outside the 100-step task. The task itself is a straight motion in pose space with zero snaps and no change of peg side. The left peg is active at the initial checkpoint. The right peg is outside the contact-report cutoff at that checkpoint. Both are active at all 100 subsequent command states.

S2 uses the existing 051-06 threading motion. It retains the first 30 contact-free steps. The first contact is step 36. The first gap intersection is step 60, and the snap is step 88. Both the initial pose W excursion of 20 mm in z and subsequent control excursions are recorded. W is in record mode for both scenes.

The shared target has a fit reference of 0.460631 mm and a stopping tolerance of 0.470631 mm. The success threshold is 2.5 mm. Penetration is measured for every rollout and is recorded without contributing to the solved verdict. Tunneling rejects a rollout. The design's separately checked maximum penetration on the 20-subdivision sweeps is 0.089560 mm in S1 and 0.245424 mm in S2.

The S1 initializations retain the designed side on both pegs, with zero snaps and 15–25 mm initial RMS. The S2 initializations finish below both pegs without passing through the gap. The NPZ files contain the shared command arrays and the fitted network commands, and the JSON files record the perturbations and branch checks.
