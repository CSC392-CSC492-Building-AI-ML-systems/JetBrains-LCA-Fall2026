from kivy.app import App
from kivy.uix.gridlayout import GridLayout
from kivy.uix.button import Button
from kivy.properties import ObjectProperty
from kivy.core.window import Window
from kivy.clock import Clock

class FocusBehavior:
    def __init__(self, **kwargs):
        super(FocusBehavior, self).__init__(**kwargs)
        self._focus = None

    def focus(self, node):
        if self._focus:
            self._focus.focus_out()
        self._focus = node
        if node:
            node.focus_in()

    def focus_out(self):
        if self._focus:
            self._focus.focus_out()
            self._focus = None

class CompoundSelectionBehavior:
    def __init__(self, **kwargs):
        super(CompoundSelectionBehavior, self).__init__(**kwargs)
        self._selected = []

    def select(self, node):
        if node not in self._selected:
            self._selected.append(node)
            node.selected = True
            self._on_selection_change()

    def deselect(self, node):
        if node in self._selected:
            self._selected.remove(node)
            node.selected = False
            self._on_selection_change()

    def _on_selection_change(self):
        print(f"Selected nodes: {[str(node.text) for node in self._selected]}")

class SelectableGrid(GridLayout, FocusBehavior, CompoundSelectionBehavior):
    def __init__(self, **kwargs):
        super(SelectableGrid, self).__init__(**kwargs)
        self.cols = 4
        self.spacing = 10
        self.padding = 10
        self._key_down_handler = None
        self._key_up_handler = None

    def on_key_down(self, instance, value):
        if self._key_down_handler:
            self._key_down_handler(value)

    def on_key_up(self, instance, value):
        if self._key_up_handler:
            self._key_up_handler(value)

    def bind_key_handlers(self, key_down_handler, key_up_handler):
        self._key_down_handler = key_down_handler
        self._key_up_handler = key_up_handler

    def navigate_by_number(self, key):
        try:
            index = int(key) - 1
            if 0 <= index < len(self.children):
                node = self.children[index]
                self.focus(node)
                self.select(node)
        except ValueError:
            pass

    def handle_touch(self, instance, touch):
        if touch.is_down:
            self.select(instance)
        elif touch.is_up:
            self.deselect(instance)

    def on_touch_down(self, touch):
        if self.children:
            for child in self.children:
                if child.collide_point(touch.x, touch.y):
                    self.handle_touch(child, touch)
                    return True
        return super(SelectableGrid, self).on_touch_down(touch)

    def on_touch_up(self, touch):
        if self.children:
            for child in self.children:
                if child.collide_point(touch.x, touch.y):
                    self.handle_touch(child, touch)
                    return True
        return super(SelectableGrid, self).on_touch_up(touch)

class TestApp(App):
    def build(self):
        grid = SelectableGrid()
        grid.bind_key_handlers(self.on_key_down, self.on_key_up)

        for i in range(1, 41):
            btn = Button(text=str(i), size_hint_y=None, height=40)
            btn.bind(on_touch_down=grid.handle_touch)
            grid.add_widget(btn)

        return grid

    def on_key_down(self, instance, value):
        if value == '1':
            grid = self.root
            grid.navigate_by_number('1')
        elif value == '2':
            grid = self.root
            grid.navigate_by_number('2')
        elif value == '3':
            grid = self.root
            grid.navigate_by_number('3')
        elif value == '4':
            grid = self.root
            grid.navigate_by_number('4')
        elif value == '5':
            grid = self.root
            grid.navigate_by_number('5')
        elif value == '6':
            grid = self.root
            grid.navigate_by_number('6')
        elif value == '7':
            grid = self.root
            grid.navigate_by_number('7')
        elif value == '8':
            grid = self.root
            grid.navigate_by_number('8')
        elif value == '9':
            grid = self.root
            grid.navigate_by_number('9')
        elif value == '0':
            grid = self.root
            grid.navigate_by_number('0')

    def on_key_up(self, instance, value):
        pass

if __name__ == '__main__':
    TestApp().run()