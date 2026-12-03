import acme
from acme import agents, environments, datasets, evaluators, loops, networks, optimizers, utils

def run_cql_agent(env_name: str, dataset_name: str, batch_size: int = 256, eval_period: int = 1000,
                  num_demo_episodes: int = 10, random_seed: int = 42, learning_rate: float = 1e-3,
                  cql_alpha: float = 1.0, cql_beta: float = 0.5, cql_tau: float = 0.005):
    
    utils.set_seed(random_seed)
    
    # Create environment
    env = environments.environment(env_name)
    
    # Load demonstrations
    dataset = datasets.load(dataset_name)
    demonstrations = datasets.sample(dataset, num_demo_episodes)
    
    # Define networks
    policy_network = networks.create_policy_network(env.observation_space, env.action_space)
    value_network = networks.create_value_network(env.observation_space)
    target_policy_network = networks.create_policy_network(env.observation_space, env.action_space)
    target_value_network = networks.create_value_network(env.observation_space)
    evaluator_network = networks.create_value_network(env.observation_space)
    
    # Initialize agents
    agent = agents.Agent(
        policy_network=policy_network,
        value_network=value_network,
        target_policy_network=target_policy_network,
        target_value_network=target_value_network,
        learning_rate=learning_rate,
        optimizer=optimizers.Adam(learning_rate)
    )
    
    # Configure CQL specific parameters
    agent.cql_alpha = cql_alpha
    agent.cql_beta = cql_beta
    agent.cql_tau = cql_tau
    
    # Setup environment loop
    loop = loops.EnvironmentLoop(
        environment=env,
        agent=agent,
        demonstrations=demonestations,
        batch_size=batch_size,
        eval_period=eval_period,
        evaluator=evaluators.ValueEvaluator(evaluator_network)
    )
    
    # Run the loop
    loop.run()
    
    return agent, loop