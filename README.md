# My_SynthER

Forked from [SynthER](https://github.com/conglu1997/SynthER)

Gym and D4RL are replaced by [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) and [Minari](https://github.com/Farama-Foundation/Minari).

Run `pip install requirements.txt` to set up the environment.

Training:

`python -m synther.diffusion.train_diffuser`

Offline RL training using saved diffusion samples:

`python -m synther.corl.algorithms.cql --checkpoints_path corl_logs/ --name SynthER --diffusion.path /PATH/TO/SAMPLES.NPZ`
