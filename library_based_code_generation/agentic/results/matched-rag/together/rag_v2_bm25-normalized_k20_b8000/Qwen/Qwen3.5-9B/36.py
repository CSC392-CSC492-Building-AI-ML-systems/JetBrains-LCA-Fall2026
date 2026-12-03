from Basilisk.utilities.MonteCarlo import Controller, RetentionPolicy, Dispersions
import scenario_AttFeedback

def run(show_plots):
    mc = Controller()
    mc.setSimulationFunction(scenario_AttFeedback.test_MonteCarloSimulation)
    mc.setExecutionFunction(scenario_AttFeedback.test_MonteCarloSimulation)
    mc.setExecutionCount(10)
    mc.setArchiveDirectory('./archive')
    mc.setSeedDispersion(Dispersions.boxAndWingParameters)
    mc.setThreadCount(4)
    mc.setVerbosity(1)
    mc.setVariableCasting(True)
    mc.setDispersionMagnitudeFile('./dispersion.txt')
    
    dispersions = [Dispersions.boxAndWingParameters, Dispersions.eigAxisAndAngleToDCM]
    for d in dispersions:
        mc.addDispersion(d)
    
    rp = RetentionPolicy()
    rp.addMessageLog('info')
    rp.addMessageLog('warning')
    rp.addDataCallback(scenario_AttFeedback.pull_and_format_df)
    mc.addRetentionPolicy(rp)
    
    mc.execute()
    
    if show_plots:
        displayPlots(mc.getData(), rp)

def displayPlots(data, retentionPolicy):
    import matplotlib.pyplot as plt
    time = data['time']
    states = data['state']
    plt.figure()
    plt.plot(time, states)
    plt.xlabel('Time')
    plt.ylabel('State')
    plt.title('State vs Time')
    plt.show()

if __name__ == '__main__':
    run(True)