## Physics implementation
Model: we describe the satellite's motion relative to a reference point on a circular orbit 500 km up, using the Clohessy–Wiltshire (CW) equations.
State: six numbers, position and velocity, in a rotating frame with radial (x), along-track (y) and cross-track (z) axes.
Why it's harder than the drone: the original SABLAS drone is a simple double integrator. In orbit there are extra pulls (tidal and Coriolis terms), so even standing still takes thrust.
Thrust limit: 0.05 m/s² per axis. Holding position becomes impossible beyond about 13.6 km radially, so everything stays inside a 20 km box.
Nominal controller: flies straight to the goal at up to 5 m/s, cancels the orbital drift, and ignores the debris. Its job is to reach the goal, not to stay safe.


## Environment
Debris field: 16 static pieces in the 20 km box, each with a 2.5 km keep-out sphere. The controller sees the 8 nearest.
Learned controller: adds a small correction on top of the nominal command. A learned barrier function (CBF) defines what counts as safe.
Three settings, all with the same debris:
CW + noise. The model is correct and the error is just random noise, as in the drone paper.
Full dynamics + thruster errors. Real orbital propagation with J2. The thrusters deliver only 80% of the command and fire 6° off, so the CW model is systematically wrong.
SysID. Same real system as setting 2, but the model is fitted to data.
Key point to stress: SABLAS takes the size of the safety condition from real data, but takes "how does my action change safety" from the model. A wrong model means the controller learns the wrong evasive manoeuvre.


## Results
Test setup: 200 test episodes per setting. The metric is how often the satellite enters a keep-out zone.

CW	Model error	SysID
Collision rate	20.5%	25.0%	30.5%
Passes within 1 km	4	9	18
CW vs model error: goes as expected. The wrong model gives more collisions, and closer ones.

SysID surprise: fitting the model made things worse. Likely reasons:

the linear fit is good on average but poor near the debris;
the data contains few big evasive commands;
the fitted model also changes the nominal controller.
Model-error plot: in setting 1 the error is random and cancels out. In setting 2 it is a constant bias that grows with the thrust.

## Conclusion
What carries over: SABLAS works in the new environment without changes and reduces collisions compared with the nominal controller.
What doesn't: no safety guarantee. Even the best setting still collides in about 1 in 5 episodes, against near-perfect results for the drone.
Main takeaway: learned safety is only as good as the model's prediction of how actions move the system. Fitting the data well on average isn't enough.
Future work:
more training seeds, plus a matched nominal-only baseline;
better model fitting that includes evasive commands;
moving debris with multi-step training;
formal verification or counterexample-guided training of the CBF.
