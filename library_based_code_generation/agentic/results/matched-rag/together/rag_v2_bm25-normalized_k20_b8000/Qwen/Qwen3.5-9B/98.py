import hydro
import mpisppy

def parse_args():
    config = hydro.Config()
    config.add_argument('--branching-factors', type=str, default='2,3,4', help='Comma-separated branching factors')
    config.add_argument('--scenario-count', type=int, default=10, help='Number of scenarios')
    config.add_argument('--enable-lagrangian', action='store_true', help='Enable Lagrangian bound spokes')
    config.add_argument('--enable-xhat', action='store_true', help='Enable xhat looper bound spokes')
    return config

def main():
    config = parse_args()
    
    # Parse branching factors
    factors_str = config.get('branching-factors')
    branching_factors = [int(x) for x in factors_str.split(',')]
    
    # Create node names from factors
    node_names = [f"node_{i}" for i in range(len(branching_factors))]
    
    # Create scenario names
    scenario_names = [f"scenario_{i}" for i in range(config.get('scenario-count'))]
    
    # Setup scenario creator and denouement
    scenario_creator = hydro.ScenarioCreator(scenario_names)
    denouement = hydro.Denouement()
    
    # Prepare arguments for vanilla cylinders
    vanilla_args = {
        'creator': scenario_creator,
        'denouement': denouement,
        'cost_func': production_cost_function
    }
    
    # Setup spokes based on configuration
    hub_dict = {}
    spoke_dict = {}
    
    if config.get('enable-lagrangian'):
        hub_dict['lagrangian'] = hydro.LagrangianBound()
        spoke_dict['lagrangian'] = [hydro.LagrangianSpoke() for _ in range(2)]
    
    if config.get('enable-xhat'):
        hub_dict['xhat'] = hydro.XhatLooperBound()
        spoke_dict['xhat'] = [hydro.XhatSpoke() for _ in range(3)]
    
    # Create wheel spinner
    wheel_spinner = hydro.WheelSpinner(hub_dict, spoke_dict)
    
    # Spin the wheel
    best_inner, best_outer = wheel_spinner.spin()
    
    print(f"Best Inner Bound: {best_inner}")
    print(f"Best Outer Bound: {best_outer}")
    
    # Condition to write solutions (e.g., if bounds are close enough)
    if best_outer - best_inner < 1e-4:
        write_spin_the_wheel_tree_solution(wheel_spinner)
        write_spin_the_wheel_first_stage_solution(wheel_spinner)

if __name__ == "__main__":
    main()