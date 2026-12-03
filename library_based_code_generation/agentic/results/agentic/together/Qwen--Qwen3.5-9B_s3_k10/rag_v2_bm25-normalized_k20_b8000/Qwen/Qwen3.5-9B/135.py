import sys
import numpy as np
from PyQt5.QtWidgets import QApplication
import pyqtgraph as pg

def main():
    app = QApplication(sys.argv)
    
    # Create the main window
    win = pg.GraphicsLayoutWidget(title="Basic plotting examples")
    win.show()
    
    # Create a grid layout with 3 rows and 3 columns
    layout = win.nextRow()
    layout = pg.GraphicsLayout()
    layout.setSpacing(0)
    layout.setContentsMargins(0, 0, 0, 0)
    
    # Define plot items
    plots = []
    
    # 1. Basic array plotting
    p1 = pg.PlotWidget()
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    p1.plot(x, y)
    p1.setTitle("Basic Array Plot")
    layout.addLayout(p1, row=0, col=0)
    plots.append(p1)
    
    # 2. Multiple curves
    p2 = pg.PlotWidget()
    p2.plot(x, np.sin(x), label='sin')
    p2.plot(x, np.cos(x), label='cos')
    p2.plot(x, np.tan(x), label='tan')
    p2.legend()
    p2.setTitle("Multiple Curves")
    layout.addLayout(p2, row=0, col=1)
    plots.append(p2)
    
    # 3. Drawing with points
    p3 = pg.PlotWidget()
    p3.plot([1, 2, 3, 4, 5], [1, 4, 2, 3, 5], pen='b', symbol='o', symbolSize=10)
    p3.setTitle("Drawing with Points")
    layout.addLayout(p3, row=0, col=2)
    plots.append(p3)
    
    # 4. Parametric plot with grid enabled
    p4 = pg.PlotWidget()
    t = np.linspace(0, 2 * np.pi, 100)
    p4.plot(t, np.sin(t), t, np.cos(t), pen='g')
    p4.enableGrid()
    p4.setTitle("Parametric Plot")
    layout.addLayout(p4, row=1, col=0)
    plots.append(p4)
    
    # 5. Scatter plot with axis labels and log scale
    p5 = pg.PlotWidget()
    p5.setLogx()
    p5.setLogy()
    p5.setLabel('left', 'Y Axis')
    p5.setLabel('bottom', 'X Axis')
    p5.scatter(x, np.random.random(100), pen=None, brush=(255, 0, 0, 100))
    p5.setTitle("Scatter Plot (Log Scale)")
    layout.addLayout(p5, row=1, col=1)
    plots.append(p5)
    
    # 6. Updating plot (will be updated by timer)
    p6 = pg.PlotWidget()
    p6.setTitle("Updating Plot")
    layout.addLayout(p6, row=1, col=2)
    plots.append(p6)
    
    # 7. Filled plot with axis disabled
    p7 = pg.PlotWidget()
    p7.showAxis('left', False)
    p7.showAxis('bottom', False)
    p7.fillBetween(0, 5, [0, 1, 2, 3, 4, 5], [0, 2, 4, 6, 8, 10], pen='r', brush='b')
    p7.setTitle("Filled Plot (No Axes)")
    layout.addLayout(p7, row=2, col=0)
    plots.append(p7)
    
    # 8. Region selection
    p8 = pg.PlotWidget()
    p8.setTitle("Region Selection")
    roi = pg.ROI([0, 0], [10, 10], movable=True, addHandle=True, invertHandle=True)
    p8.addItem(roi)
    p8.plot(x, y)
    layout.addLayout(p8, row=2, col=1)
    plots.append(p8)
    
    # 9. Zoom on selected region
    p9 = pg.PlotWidget()
    p9.setTitle("Zoom on Selected Region")
    roi2 = pg.ROI([0, 0], [10, 10], movable=True, addHandle=True, invertHandle=True)
    p9.addItem(roi2)
    p9.plot(x, y)
    layout.addLayout(p9, row=2, col=2)
    plots.append(p9)
    
    # Timer to update the updating plot
    timer = pg.QtCore.QTimer()
    timer.timeout.connect(lambda: update_plot(p6))
    timer.start(100)  # Update every 100ms
    
    sys.exit(app.exec_())

def update_plot(plot_widget):
    x = np.linspace(0, 10, 100)
    y = np.sin(x + np.sin(time.time()))
    plot_widget.clear()
    plot_widget.plot(x, y)

if __name__ == '__main__':
    import time
    main()