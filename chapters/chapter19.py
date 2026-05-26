import gymnasium as gym

env = gym.make('CartPole-v1', render_mode="human")
env.observation_space
env.action_space
env.reset()
env.render()