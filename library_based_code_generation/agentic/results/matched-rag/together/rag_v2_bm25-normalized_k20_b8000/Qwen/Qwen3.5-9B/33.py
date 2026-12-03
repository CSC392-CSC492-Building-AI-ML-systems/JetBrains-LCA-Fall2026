import sys
import numpy as np
from PyQt5.QtWidgets import QApplication
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui

def main():
    # Create application
    app = QApplication(sys.argv)
    
    # Create main window
    win = pg.GraphicsLayoutWidget()
    win.setWindowTitle("PyQtGraph Multi-Plot Example")
    
    # Create three plots using addPlot on the GraphicsLayoutWidget
    plot1 = win.addPlot()
    plot2 = win.addPlot()
    plot3 = win.addPlot()
    
    # Generate test images
    img1 = np.random.rand(100, 100)
    img2 = np.random.rand(100, 100)
    img3 = np.random.rand(100, 100)
    
    # Plot 1: Non-interactive image with integrated vertical color bar
    item1 = pg.ImageItem(img1)
    plot1.addItem(item1)
    plot1.setInteractive(False)
    cbar1 = pg.ColorBarItem(values=img1)
    plot1.addItem(cbar1)
    cbar1.setOrientation('v')
    
    # Plot 2: Interactive noisy image with integrated horizontal color bar
    item2 = pg.ImageItem(img2)
    plot2.addItem(item2)
    cbar2 = pg.ColorBarItem(values=img2)
    plot2.addItem(cbar2)
    cbar2.setOrientation('h')
    
    # Plot 3: Noisy image sharing a separate color bar with Plot 4
    # Since we only have 3 plots requested in the instruction but the description mentions "third and fourth plots",
    # we will create a fourth plot to satisfy the "third and fourth plots should display noisy images and share a separate color bar" requirement.
    plot4 = win.addPlot()
    
    item3 = pg.ImageItem(img3)
    plot3.addItem(item3)
    
    item4 = pg.ImageItem(img3)  # Same image for plot 4
    plot4.addItem(item4)
    
    # Create a shared color bar for plots 3 and 4
    # We need to combine the images or just use one image for the color bar
    shared_img = np.vstack([img3, img3])
    cbar_shared = pg.ColorBarItem(values=shared_img)
    plot3.addItem(cbar_shared)
    plot4.addItem(cbar_shared)
    
    # Show the window
    win.show()
    
    # Start Qt event loop
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()