import os
import sys
from Basilisk.utilities import MonteCarloSimulation

def rerunMonteCarlo(scenarioName, numProcesses, runNumbers, retentionPolicies=None):
    """
    Rerun a set or subset of Monte Carlo simulations using the Basilisk library.
    
    Parameters:
    scenarioName (str): Name of the scenario to run.
    numProcesses (int): Number of processes to spawn.
    runNumbers (list): List of run numbers to rerun.
    retentionPolicies (list, optional): List of retention policies to add.
    """
    mc = MonteCarloSimulation.MonteCarloSimulation()
    
    # Set initial conditions directory
    icDir = os.path.join(os.getcwd(), 'InitialConditions')
    mc.setICDir(icDir)
    
    # Set archive directory
    archiveDir = os.path.join(os.getcwd(), 'Archive')
    mc.setArchiveDir(archiveDir)
    
    # Set execution count
    mc.setExecutionCount(100)
    
    # Set whether to disperse seeds
    mc.setShouldDisperseSeeds(True)
    
    # Set whether to archive parameters
    mc.setShouldArchiveParameters(True)
    
    # Add retention policies if specified
    if retentionPolicies:
        for policy in retentionPolicies:
            mc.addRetentionPoliciesToSim(policy)
    
    # Extract subset of runs
    mc.extractSubsetOfRuns(runNumbers)
    
    # Run initial conditions
    mc.runInitialConditions()
    
    # Run the simulation
    mc.run(numProcesses)

if __name__ == '__main__':
    rerunMonteCarlo('MyScenario', 4, [1, 2, 3], ['Policy1', 'Policy2'])