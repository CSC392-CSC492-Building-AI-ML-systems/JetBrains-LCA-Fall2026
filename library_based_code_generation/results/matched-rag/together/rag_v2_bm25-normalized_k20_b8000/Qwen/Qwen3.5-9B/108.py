from nplab import experiment, ExperimentGuiMixin, ExperimentWithGui, ExperimentStopped
from nplab.dummy_instruments import DummySpectrometer, DummyShutter
import time

class MyExperiment(ExperimentWithGui, ExperimentGuiMixin):
    def __init__(self):
        super(MyExperiment, self).__init__()
        self.spectrometer = DummySpectrometer()
        self.shutter = DummyShutter()
        self.irradiation_time = 1.0
        self.wait_time = 0.5

    def setup(self):
        self.spectrometer.reset_and_configure()
        self.shutter.reset_and_configure()

    def run(self):
        self.shutter.open()
        time.sleep(self.irradiation_time)
        self.shutter.close()
        time.sleep(self.wait_time)
        spectrum = self.spectrometer.take_spectrum()
        return spectrum

    def on_gui_start(self):
        self.add_slider("Irradiation Time (s)", self.irradiation_time, 0.1, 10.0, 0.1)
        self.add_slider("Wait Time (s)", self.wait_time, 0.1, 10.0, 0.1)
        self.add_button("Start Experiment", self.run_experiment)
        self.add_data_browser("Spectrum Data", self.spectrometer)
        self.add_control("Shutter", self.shutter)

if __name__ == "__main__":
    exp = MyExperiment()
    exp.run_experiment()