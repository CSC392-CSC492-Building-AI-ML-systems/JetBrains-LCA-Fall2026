from Basilisk.utilities.MonteCarlo import Controller, RetentionPolicy, Dispersions
import scenario_AttFeedback
import matplotlib.pyplot as plt

def run(show_plots):
    mc = Controller()
    mc.setSimulationFunction(scenario_AttFeedback.sim)
    mc.setExecutionFunction(scenario_AttFeedback.exec)
    mc.setExecutionCount(100)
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
    rp.addMessageLog(scenario_AttFeedback.msgLog)
    rp.setDataCallback(scenario_AttFeedback.dataCallback)
    mc.addRetentionPolicy(rp)
    
    mc.execute()
    
    if show_plots:
        displayPlots(mc.getData(), rp)

def displayPlots(data, retentionPolicy):
    time = data['time']
    states = data['states']
    plt.figure()
    plt.plot(time, states)
    plt.xlabel('Time')
    plt.ylabel('States')
    plt.show()

if __name__ == '__main__':
    run(True)