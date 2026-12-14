import eval as ev
import numpy as np
from env import EnvConfig
if __name__ == '__main__':
    ev.OUT = ev.os.path.join(ev.HERE, "out", "noise_pilot")
    ev.EVAL_SEED = 951234
    for std in [0., .60653, .1, .2]:
        rng = np.random.default_rng(328)
        ev.evaluate(str(std), EnvConfig(residual=True, rebound_aware=True),
                     lambda obs: rng.normal(0,std,5), 40, 8)
