import argparse
import os
from mpi_sppy import WheelSpinner, scenario_creator, CrossScenarioHub, find_spokes, scenario_names_creator, parse_command_line, spin_the_wheel, write_spin_the_wheel_tree_solution, write_spin_the_wheel_first_stage_solution, scenario_tree_directory

def parse_arguments():
    parser = argparse.ArgumentParser(description="Spin the wheel for scenario generation")
    parser.add_argument("--scenarios", type=str, nargs="+", help="List of scenario names to generate")
    parser.add_argument("--output-dir", type=str, default=".", help="Directory to write solutions")
    parser.add_argument("--hub-type", type=str, default="CrossScenarioHub", help="Type of hub to use")
    parser.add_argument("--extensions", type=str, nargs="+", default=[], help="List of extensions to apply")
    parser.add_argument("--spokes", type=str, nargs="+", default=[], help="List of spokes to add")
    return parser.parse_args()

def setup_config(args):
    config = {
        "scenarios": args.scenarios,
        "output_dir": args.output_dir,
        "hub_type": args.hub_type,
        "extensions": args.extensions,
        "spokes": args.spokes
    }
    return config

def main():
    args = parse_arguments()
    config = setup_config(args)
    
    available_scenarios = ["scenario_1", "scenario_2", "scenario_3", "scenario_4", "scenario_5"]
    if not any(sc in available_scenarios for sc in config["scenarios"]):
        print("Error: One or more scenarios are not in the predefined list.")
        return

    scenario_creator_obj = scenario_creator()
    hub = CrossScenarioHub()
    
    for ext in config["extensions"]:
        hub.add_extension(ext)
    
    for spoke in config["spokes"]:
        hub.add_spoke(spoke)
    
    wheel = WheelSpinner(hub=hub, spokes=find_spokes(hub))
    
    if config["output_dir"]:
        write_spin_the_wheel_tree_solution(wheel, config["output_dir"])
        write_spin_the_wheel_first_stage_solution(wheel, config["output_dir"])

if __name__ == "__main__":
    main()