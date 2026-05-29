from calibration_envs.rabi.env import RabiCalibrationEnv

class Agent:
    def __init__(self, env):
        self.env = env

    def explore():
        pass

    def act():
        pass

    def step():
        pass

    def solve():
        pass


if __name__ == "__main__":
    env = RabiCalibrationEnv()
    env.reset()
    for _ in range(10):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        print(f"Action: {action}, Reward: {reward}, Done: {done}, Info: {info}")
