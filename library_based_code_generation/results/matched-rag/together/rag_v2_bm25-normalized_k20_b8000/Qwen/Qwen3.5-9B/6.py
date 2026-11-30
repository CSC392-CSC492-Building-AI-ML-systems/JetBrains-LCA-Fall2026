import sys
import argparse
import time
from urwid import (
    Text, Edit, ListBox, ListWalker, SimpleFocusListWalker,
    Divider, Padding, Align, Columns, BoxAdapter,
    BaseWidget, Widget, WidgetWrap,
    SolidFill, LineBox, Overlay,
    AttrMap, AttrWrap,
    CheckBox, RadioButton, ProgressBar,
    Scrollable,
    MainLoop,
    event_loop,
    signals,
    util
)
from crystal_fontz import CrystalFontZ

class CustomCharSet:
    def __init__(self):
        self.check_box = chr(0x25A1)  # Empty square
        self.check_box_checked = chr(0x25A0)  # Full square
        self.radio_empty = chr(0x25CB)  # Empty circle
        self.radio_checked = chr(0x2611)  # Checked circle
        self.progress_empty = chr(0x2591)  # Light shade
        self.progress_fill = chr(0x2588)  # Heavy shade
        self.slider_track = chr(0x2500)  # Horizontal line
        self.slider_fill = chr(0x2588)  # Heavy shade
        self.arrow_right = chr(0x2192)  # Right arrow
        self.arrow_left = chr(0x2190)  # Left arrow

class LCDController:
    def __init__(self, device_path):
        self.device_path = device_path
        self.cfz = CrystalFontZ(device_path)
        self.cfz.init()
        self.cfz.set_font("635")
        self.brightness = 50
        self.contrast = 50
        self.cursor_style = 0
        self.led_colors = [0, 0, 0, 0]
        self.menu_stack = []
        self.current_menu = "main"
        
    def set_brightness(self, value):
        self.brightness = value
        self.cfz.set_brightness(value)
        
    def set_contrast(self, value):
        self.contrast = value
        self.cfz.set_contrast(value)
        
    def set_cursor_style(self, style):
        self.cursor_style = style
        self.cfz.set_cursor_style(style)
        
    def set_led_color(self, index, color):
        if 0 <= index < 4:
            self.led_colors[index] = color
            self.cfz.set_led_color(index, color)
            
    def push_menu(self, menu_name):
        self.menu_stack.append(self.current_menu)
        self.current_menu = menu_name
        
    def pop_menu(self):
        if self.menu_stack:
            self.current_menu = self.menu_stack.pop()
            
    def get_current_menu(self):
        return self.current_menu

class CustomListBox(ListBox):
    def __init__(self, items, controller):
        self.controller = controller
        self.items = items
        super().__init__(SimpleFocusListWalker(items))
        
    def get_focus(self):
        return self.focus, self.focus_items
        
    def set_focus(self, item):
        self.focus = item
        self.focus_items = self.focus_items
        
    def selectable(self):
        return True
        
    def keypress(self, size, key):
        col, row = size
        focus_item, _ = self.get_focus()
        
        if key == 'up':
            if self.focus > 0:
                self.set_focus(self.focus - 1)
                return True
        elif key == 'down':
            if self.focus < len(self.items) - 1:
                self.set_focus(self.focus + 1)
                return True
        elif key == 'enter':
            if focus_item == 'display_settings':
                self.controller.push_menu('display_settings')
                return True
            elif focus_item == 'cursor_settings':
                self.controller.push_menu('cursor_settings')
                return True
            elif focus_item == 'led_settings':
                self.controller.push_menu('led_settings')
                return True
            elif focus_item == 'about':
                self.controller.push_menu('about')
                return True
            elif focus_item == 'back':
                self.controller.pop_menu()
                return True
        elif key == 'left':
            if self.focus > 0:
                self.set_focus(self.focus - 1)
                return True
        elif key == 'right':
            if self.focus < len(self.items) - 1:
                self.set_focus(self.focus + 1)
                return True
                
        return False

class SettingsWidget(Widget):
    def __init__(self, title, controller, callback):
        self.title = title
        self.controller = controller
        self.callback = callback
        self.brightness = 50
        self.contrast = 50
        self.widgets = []
        
    def render(self, size, focus=False):
        if size is None:
            return self
        
        width, height = size
        
        # Create brightness slider
        brightness_text = Text(f"Brightness: {self.brightness}%")
        brightness_slider = ProgressBar(
            self.brightness, 
            100, 
            self.brightness, 
            100,
            self.brightness,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100,
            100