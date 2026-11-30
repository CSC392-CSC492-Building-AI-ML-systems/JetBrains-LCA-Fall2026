import argparse
import os
from mpi_sppy import WheelSpinner, spin_the_wheel, write_spin_the_wheel_tree_solution, write_spin_the_wheel_first_stage_solution, main, production_cost_function, _main_body, APH_main, fwph_main, ph_main, _set_weights_and_solve, calculate_spinning_reserve_available_rule_part_a, enforce_storage_input_limits_rule_part_a, enforce_storage_output_limits_rule_part_a, setUp, _look_and_leap, add_and_assign, _add_data_and_write, _write_W_and_xbar, _enable_W_and_prox, _disable_W_and_prox

def parse_arguments():
    parser = argparse.ArgumentParser(description="Spin the wheel for scenario generation and solution writing.")
    parser.add_argument("--hub", type=str, help="Path to the hub file.")
    parser.add_argument("--spokes", type=str, nargs="+", help="List of spoke files.")
    parser.add_argument("--scenarios", type=str, nargs="+", help="List of scenario names to generate.")
    parser.add_argument("--solution-dir", type=str, help="Directory to write solutions to.")
    parser.add_argument("--config-file", type=str, help="Path to a configuration file.")
    return parser.parse_args()

def setup_config(args):
    config = {}
    if args.hub:
        config["hub"] = args.hub
    if args.spokes:
        config["spokes"] = args.spokes
    if args.scenarios:
        config["scenarios"] = args.scenarios
    if args.solution_dir:
        config["solution_dir"] = args.solution_dir
    if args.config_file:
        # Placeholder for loading external config
        config["external_config"] = args.config_file
    return config

def main():
    args = parse_arguments()
    config = setup_config(args)
    
    available_scenarios = ["scenario_a", "scenario_b", "scenario_c", "scenario_d", "scenario_e"]
    
    if not args.scenarios:
        print("Error: No scenarios provided.")
        return
    
    for scenario in args.scenarios:
        if scenario not in available_scenarios:
            print(f"Warning: Scenario '{scenario}' is not in the predefined list of available scenarios.")
            continue
    
    extensions = []
    spokes_list = []
    
    if config.get("hub"):
        hub_path = config["hub"]
        spokes_list = config.get("spokes", [])
        extensions = ["extension_a", "extension_b"]
    
    wheel = WheelSpinner(hub=hub_path, spokes=spokes_list, extensions=extensions)
    
    if config.get("solution_dir"):
        solution_dir = config["solution_dir"]
        os.makedirs(solution_dir, exist_ok=True)
        wheel.spin()
        write_spin_the_wheel_tree_solution(wheel, solution_dir)
        write_spin_the_wheel_first_stage_solution(wheel, solution_dir)
    else:
        wheel.spin()
    
    print("Wheel spinning completed.")

if __name__ == "__main__":
    main()