import sys
import silx.gui
from silx.gui import qt
from silx.gui.widgets import WaitingPushButton, ThreadPoolPushButton, RangeSlider, LegendIconWidget, ElidedLabel
from silx.gui.utils import exceptionHandler
from silx.gui.app import Application

def main():
    app = Application()
    
    @exceptionHandler
    def create_widgets():
        window = qt.QMainWindow()
        window.setWindowTitle("Silx Widgets Demo")
        layout = qt.QVBoxLayout()
        window.setCentralWidget(qt.QWidget())
        central_widget = window.centralWidget()
        central_widget.setLayout(layout)
        
        # WaitingPushButton
        waiting_btn = WaitingPushButton("Waiting Button")
        waiting_btn.clicked.connect(lambda: waiting_btn.swapWaiting())
        layout.addWidget(qt.QLabel("WaitingPushButton:"))
        layout.addWidget(waiting_btn)
        
        # ThreadPoolPushButton
        thread_pool_btn = ThreadPoolPushButton("Compute Power")
        def compute_power():
            result = 2 ** 10
            return result
        thread_pool_btn.clicked.connect(compute_power)
        layout.addWidget(qt.QLabel("ThreadPoolPushButton:"))
        layout.addWidget(thread_pool_btn)
        
        # RangeSlider
        slider = RangeSlider(0, 100, 50)
        def on_slider_change(value):
            print(f"Slider value changed to: {value}")
        slider.valueChanged.connect(on_slider_change)
        slider.positionChanged.connect(on_slider_change)
        layout.addWidget(qt.QLabel("RangeSlider:"))
        layout.addWidget(slider)
        
        # LegendIconWidget
        legend_widget = LegendIconWidget()
        layout.addWidget(qt.QLabel("LegendIconWidget:"))
        layout.addWidget(legend_widget)
        
        # ElidedLabel
        long_text = "This is a very long text that should be elided if the label is too small to display it completely."
        elided_label = ElidedLabel(long_text)
        elided_label.setElideMode(qt.QTextElide.ElideRight)
        layout.addWidget(qt.QLabel("ElidedLabel:"))
        layout.addWidget(elided_label)
        
        window.resize(600, 400)
        window.show()
    
    create_widgets()
    app.exec_()
    app.quit()

if __name__ == "__main__":
    main()