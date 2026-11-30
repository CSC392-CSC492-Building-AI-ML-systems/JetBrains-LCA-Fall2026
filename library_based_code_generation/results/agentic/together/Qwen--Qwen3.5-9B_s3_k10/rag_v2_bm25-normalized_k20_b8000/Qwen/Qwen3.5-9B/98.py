import hydro
import mpisppy

def parse_args():
    parser = hydro.ArgumentParser(description="Spin the Wheel Solver")
    parser.add_argument("--branching-factors", type=str, nargs="+", default=[2, 3])
    parser.add_argument("--scenario-count", type=int, default=10)
    parser.add_argument("--enable-w-prox", action="store_true")
    args = parser.parse_args()
    return hydro.Config(args)

def main():
    config = parse_args()
    branching_factors = config.branching_factors
    if len(branching_factors) == 0:
        raise ValueError("Branching factors cannot be empty")
    
    node_names = [f"node_{i}" for i in range(len(branching_factors))]
    scenario_names = [f"scenario_{i}" for i in range(config.scenario_count)]
    
    scenario_creator = hydro.ScenarioCreator(scenario_names)
    denouement = hydro.Denouement()
    
    vanilla_args = {
        "production_cost": production_cost_function,
        "weights": None
    }
    
    hub_dict = {}
    spoke_dict = {}
    
    if config.enable_w_prox:
        lagrangian_spokes = hydro.setup_lagrangian_spokes(branching_factors)
        xhat_looper_spokes = hydro.setup_xhat_looper_spokes(branching_factors)
        spoke_dict.update(lagrangian_spokes)
        spoke_dict.update(xhat_looper_spokes)
    
    wheel_spinner = hydro.WheelSpinner(hub_dict, spoke_dict)
    wheel_spinner.spin()
    
    best_inner = wheel_spinner.best_inner_bound
    best_outer = wheel_spinner.best_outer_bound
    print(f"Best Inner Bound: {best_inner}")
    print(f"Best Outer Bound: {best_outer}")
    
    if best_inner > 0:
        hydro.write_spin_the_wheel_tree_solution()
        hydro.write_spin_the_wheel_first_stage_solution()

if __name__ == "__main__":
    main()