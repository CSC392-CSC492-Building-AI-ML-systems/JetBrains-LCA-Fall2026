import sys
import silx.gui
from silx.gui import qt
from silx.gui.widgets import WaitingPushButton, ThreadPoolPushButton, RangeSlider, LegendIconWidget, ElidedLabel
from silx.gui.utils import silxGlobalThreadPool
from silx.gui.widgets import TestThreadPoolPushButton

class MainWindow(qt.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Silx Widgets Demo")
        self.setGeometry(100, 100, 800, 600)
        
        self.central_widget = qt.QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = qt.QVBoxLayout(self.central_widget)
        
        self.layout.setSpacing(10)
        self.layout.setContentsMargins(10, 10, 10, 10)
        
        # WaitingPushButton
        self.waiting_btn = WaitingPushButton("Waiting Button")
        self.waiting_btn.setToolTip("Click to toggle waiting state")
        self.waiting_btn.clicked.connect(self.toggle_waiting)
        self.layout.addWidget(qt.QLabel("WaitingPushButton:"))
        self.layout.addWidget(self.waiting_btn)
        
        # ThreadPoolPushButton
        self.thread_pool_btn = ThreadPoolPushButton("Compute Power")
        self.thread_pool_btn.setToolTip("Computes 2^10 in a thread pool")
        self.thread_pool_btn.clicked.connect(self.compute_power)
        self.layout.addWidget(qt.QLabel("ThreadPoolPushButton:"))
        self.layout.addWidget(self.thread_pool_btn)
        
        # Test ThreadPool PushButton
        self.test_thread_btn = TestThreadPoolPushButton("Test Thread Pool")
        self.test_thread_btn.clicked.connect(self.test_thread_pool)
        self.layout.addWidget(qt.QLabel("TestThreadPoolPushButton:"))
        self.layout.addWidget(self.test_thread_btn)
        
        # RangeSlider
        self.slider = RangeSlider(0, 100, 50)
        self.slider.valueChanged.connect(self.on_slider_value_changed)
        self.slider.positionChanged.connect(self.on_slider_position_changed)
        self.layout.addWidget(qt.QLabel("RangeSlider:"))
        self.layout.addWidget(self.slider)
        
        # LegendIconWidget
        self.legend_widget = LegendIconWidget()
        self.legend_widget.setColormap("viridis")
        self.legend_widget.setLineStyle("solid")
        self.legend_widget.setSymbol("circle")
        self.layout.addWidget(qt.QLabel("LegendIconWidget:"))
        self.layout.addWidget(self.legend_widget)
        
        # ElidedLabel
        self.long_text = "This is a very long text that should be elided if the label is too small to display it completely. " * 5
        self.elided_label = ElidedLabel(self.long_text)
        self.elided_label.setElideMode(qt.QTextElide.ElideRight)
        self.elided_label.setWordWrap(True)
        self.layout.addWidget(qt.QLabel("ElidedLabel (Right Elide):"))
        self.layout.addWidget(self.elided_label)
        
        self.elided_label2 = ElidedLabel(self.long_text)
        self.elided_label2.setElideMode(qt.QTextElide.ElideMiddle)
        self.elided_label2.setWordWrap(True)
        self.layout.addWidget(qt.QLabel("ElidedLabel (Middle Elide):"))
        self.layout.addWidget(self.elided_label2)
        
        self.elided_label3 = ElidedLabel(self.long_text)
        self.elided_label3.setElideMode(qt.QTextElide.ElideNone)
        self.elided_label3.setWordWrap(True)
        self.layout.addWidget(qt.QLabel("ElidedLabel (No Elide):"))
        self.layout.addWidget(self.elided_label3)
        
        self.status_bar = qt.QStatusBar()
        self.setStatusBar(self.status_bar)
        
    def toggle_waiting(self):
        self.waiting_btn.swapWaiting()
        self.status_bar.showMessage(f"Waiting state: {self.waiting_btn.waiting()}")
        
    def compute_power(self):
        try:
            result = 2 ** 10
            self.status_bar.showMessage(f"Computed 2^10 = {result}")
        except Exception as e:
            self.status_bar.showMessage(f"Error: {e}")
            
    def test_thread_pool(self):
        try:
            silxGlobalThreadPool.execute(testAGauss)
            self.status_bar.showMessage("Test thread pool task submitted")
        except Exception as e:
            self.status_bar.showMessage(f"Error: {e}")
            
    def on_slider_value_changed(self, value):
        self.status_bar.showMessage(f"Slider value changed to: {value}")
        
    def on_slider_position_changed(self, value):
        self.status_bar.showMessage(f"Slider position changed to: {value}")
        
    def closeEvent(self, event):
        silxGlobalThreadPool.shutdown()
        event.accept()

def testAGauss():
    import numpy as np
    from silx.math import fitGauss
    x = np.linspace(-5, 5, 100)
    y = np.exp(-x**2)
    return fitGauss(x, y)

if __name__ == "__main__":
    app = qt.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())