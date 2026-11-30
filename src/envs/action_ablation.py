"""Action-only wrapper; no changes to original accounting."""
def effective_action(variant, action, shares):
    if variant not in ("A0","A2") or action not in range(2 if variant=="A0" else 5) or shares<0:
        raise ValueError("invalid action")
    if variant=="A0": return 4*action
    if action and shares and shares*action//4==0:
        return 4 if shares==1 else 2
    return action

def make_action_env(raw, variant):
    import gymnasium as gym
    class ActionEnv(gym.Wrapper):
        def __init__(self):
            super().__init__(raw)
            self.action_space=gym.spaces.Discrete(2 if variant=="A0" else 5)
        def reset(self, **kwargs):
            obs,info=self.env.reset(**kwargs)
            self.shares=self.env.initial_shares
            return obs,info
        def step(self, action):
            if not self.action_space.contains(action): raise ValueError("invalid action")
            action=int(action)
            effective=effective_action(variant,action,self.shares)
            obs,r,term,trunc,info=self.env.step(effective)
            self.shares=info["shares_remaining"]
            return obs,r,term,trunc,dict(info,requested_action=action,effective_action=effective)
    return ActionEnv()
