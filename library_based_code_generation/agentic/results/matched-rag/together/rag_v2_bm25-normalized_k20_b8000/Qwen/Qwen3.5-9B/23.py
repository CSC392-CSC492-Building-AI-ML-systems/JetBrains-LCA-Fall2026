from kivy.app import App
from kivy.uix.gridlayout import GridLayout
from kivy.uix.button import Button
from kivy.properties import ObjectProperty
from kivy.core.window import Window
from kivy.clock import Clock

class FocusBehavior:
    def __init__(self, **kwargs):
        super(FocusBehavior, self).__init__(**kwargs)
        self._focused = None

    def focus(self, widget):
        if self._focused:
            self._focused.focus_out()
        self._focused = widget
        if widget:
            widget.focus_in()

    def focus_out(self):
        if self._focused:
            self._focused.focus_out()
            self._focused = None

class CompoundSelectionBehavior:
    def __init__(self, **kwargs):
        super(CompoundSelectionBehavior, self).__init__(**kwargs)
        self._selected = []

    def select(self, widget):
        if widget not in self._selected:
            self._selected.append(widget)
            widget.selected = True
            self._on_selection_change()

    def deselect(self, widget):
        if widget in self._selected:
            self._selected.remove(widget)
            widget.selected = False
            self._on_selection_change()

    def _on_selection_change(self):
        print(f"Selected nodes: {[str(w.text) for w in self._selected]}")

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

    def navigate_by_number(self, key):
        try:
            index = int(key) - 1
            if 0 <= index < len(self.children):
                self.focus(self.children[index])
        except ValueError:
            pass

    def select_with_key_down(self, key):
        if key == 'space':
            if self._focused:
                self.select(self._focused)
        elif key == 'backspace':
            if self._focused:
                self.deselect(self._focused)

    def select_with_touch(self, instance, value):
        if value['button'] == 1:
            self.select(instance)
        elif value['button'] == 2:
            self.deselect(instance)

    def on_touch_down(self, touch):
        if self._focused:
            self._focused.on_touch_down(touch)
        return super(SelectableGrid, self).on_touch_down(touch)

    def on_touch_up(self, touch):
        if self._focused:
            self._focused.on_touch_up(touch)
        return super(SelectableGrid, self).on_touch_up(touch)

class TestApp(App):
    def build(self):
        Window.size = (800, 600)
        grid = SelectableGrid()
        grid.bind(on_key_down=self._on_key_down, on_key_up=self._on_key_up)

        for i in range(1, 41):
            btn = Button(text=str(i), size_hint_y=None, height=40)
            btn.bind(on_touch_down=grid.select_with_touch)
            grid.add_widget(btn)

        return grid

    def _on_key_down(self, instance, value):
        if value['key'] == 'n':
            grid = instance
            grid.navigate_by_number(value['text'])
        elif value['key'] == 'space':
            grid = instance
            grid.select_with_key_down('space')
        elif value['key'] == 'backspace':
            grid = instance
            grid.select_with_key_down('backspace')

    def _on_key_up(self, instance, value):
        pass

if __name__ == '__main__':
    TestApp().run()