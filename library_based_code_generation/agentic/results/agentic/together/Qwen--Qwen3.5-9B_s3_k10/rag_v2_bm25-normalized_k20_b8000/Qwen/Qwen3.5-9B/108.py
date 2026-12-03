from nplab import experiment, ExperimentWithGui, Shutter, Spectrometer, ExperimentStopped
import time

class DummyShutter:
    def __init__(self):
        self.open = False
    def open_shutter(self):
        self.open = True
    def close_shutter(self):
        self.open = False
    def is_open(self):
        return self.open

class DummySpectrometer:
    def __init__(self):
        self.data = []
    def take_spectrum(self, integration_time):
        time.sleep(integration_time / 1000.0)
        return [float(i) for i in range(100)]
    def get_spectrum(self):
        return self.data

def run_experiment(irradiation_time, wait_time):
    shutter = DummyShutter()
    spectrometer = DummySpectrometer()
    
    shutter.open_shutter()
    time.sleep(irradiation_time / 1000.0)
    shutter.close_shutter()
    time.sleep(wait_time / 1000.0)
    
    spectrum = spectrometer.take_spectrum(100)
    return spectrum

class MyExperiment(ExperimentWithGui):
    def __init__(self):
        super().__init__()
        self.irradiation_time = 1000
        self.wait_time = 500
        self.spectrum = None
        
    def setup(self):
        self.spectrum = run_experiment(self.irradiation_time, self.wait_time)
        
    def on_irradiation_time_changed(self, value):
        self.irradiation_time = value
        
    def on_wait_time_changed(self, value):
        self.wait_time = value
        
    def get_irradiation_time(self):
        return self.irradiation_time
        
    def get_wait_time(self):
        return self.wait_time
        
    def get_spectrum(self):
        return self.spectrum
        
    def run(self):
        self.setup()
        
    def stop(self):
        raise ExperimentStopped()

if __name__ == "__main__":
    exp = MyExperiment()
    exp.run()
    print("Spectrum acquired:", exp.get_spectrum())