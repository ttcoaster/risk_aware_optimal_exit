"""S0: remove normalized market features, preserve account state and shape."""
import numpy as np

def mask_market(obs):
    x=np.asarray(obs)
    if x.shape!=(9,) or not np.isfinite(x).all():
        raise ValueError('invalid S1 observation')
    result=x.copy()
    result[:5]=0
    return result

def make_state_env(env):
    import gymnasium as gym
    if env.observation_space.shape!=(9,) or env.action_space.n!=5:
        raise ValueError('unexpected baseline spaces')
    class MarketMasked(gym.ObservationWrapper):
        def observation(self, observation):
            result=mask_market(observation)
            if not self.observation_space.contains(result):
                raise ValueError('invalid masked observation')
            return result
    return MarketMasked(env)
