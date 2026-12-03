import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rlberry.agents import UCB1Agent, UCBVAgent, ETCAgent, MOSSAgent, IMEDAgent, NPTSAgent, EXP3Agent
from rlberry.envs import BernoulliBanditEnv
from rlberry.exploration_methods import RandomExploration
from rlberry.wrappers import WriterWrapper
from rlberry.experiment import ExperimentManager

# Set random seed for reproducibility
np.random.seed(42)

# Define problem parameters
n_arms = 5
n_steps = 1000
probabilities = [0.1, 0.3, 0.5, 0.7, 0.9]  # True probabilities for each arm

# Create the environment
env = BernoulliBanditEnv(n_arms, probabilities=probabilities)

# Define agents
agents_dict = {
    'UCB': UCB1Agent(env, n_steps=n_steps),
    'UCBV': UCBVAgent(env, n_steps=n_steps),
    'ETC': ETCAgent(env, n_steps=n_steps),
    'MOSS': MOSSAgent(env, n_steps=n_steps),
    'IMED': IMEDAgent(env, n_steps=n_steps),
    'NPTS': NPTSAgent(env, n_steps=n_steps),
    'EXP3': EXP3Agent(env, n_steps=n_steps)
}

# Wrap agents with WriterWrapper to track actions and rewards
wrapped_agents = {}
for name, agent in agents_dict.items():
    wrapped_agents[name] = WriterWrapper(agent, ['action', 'reward'])

# Create experiment manager
experiment_manager = ExperimentManager(
    env=env,
    agents=wrapped_agents,
    n_steps=n_steps,
    n_repetitions=10,
    seed=42
)

# Run the experiment
experiment_manager.run()

# Extract data from the experiment manager
results = experiment_manager.get_results()

# Prepare data for plotting
cumulative_regrets = []
cumulative_pseudo_regrets = []
arm_selections = []

for agent_name, agent_data in results.items():
    # Cumulative regret
    cumulative_regrets.append(agent_data['cumulative_regret'])
    
    # Cumulative pseudo-regret (assuming it's available or approximated)
    cumulative_pseudo_regrets.append(agent_data['cumulative_pseudo_regret'])
    
    # Arm selections
    arm_selections.append(agent_data['arm_selections'])

# Plot cumulative regret
plt.figure(figsize=(12, 6))
sns.set_style("whitegrid")
for i, agent_name in enumerate(results.keys()):
    plt.plot(range(n_steps), cumulative_regrets[i], label=agent_name, linestyle='--', linewidth=2)
plt.title('Cumulative Regret')
plt.xlabel('Steps')
plt.ylabel('Regret')
plt.legend()
plt.show()

# Plot cumulative pseudo-regret
plt.figure(figsize=(12, 6))
for i, agent_name in enumerate(results.keys()):
    plt.plot(range(n_steps), cumulative_pseudo_regrets[i], label=agent_name, linestyle=':', linewidth=2)
plt.title('Cumulative Pseudo-Regret')
plt.xlabel('Steps')
plt.ylabel('Pseudo-Regret')
plt.legend()
plt.show()

# Plot arm selections
plt.figure(figsize=(12, 6))
for i, agent_name in enumerate(results.keys()):
    plt.plot(range(n_steps), arm_selections[i], label=agent_name, linestyle='-', linewidth=2)
plt.title('Arm Selections Over Time')
plt.xlabel('Steps')
plt.ylabel('Number of Selections')
plt.legend()
plt.show()