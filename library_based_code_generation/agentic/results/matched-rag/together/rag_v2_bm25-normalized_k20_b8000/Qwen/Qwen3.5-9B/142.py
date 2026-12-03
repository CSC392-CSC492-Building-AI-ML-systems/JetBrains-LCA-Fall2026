import urwid
import os

class LazyTextWalker(urwid.TextWalker):
    def __init__(self, filename, chunk_size=1024):
        self.filename = filename
        self.chunk_size = chunk_size
        self._cache = {}
        self._current_chunk = 0
        self._total_lines = 0
        self._load()

    def _load(self):
        if self.filename not in self._cache:
            try:
                with open(self.filename, 'r') as f:
                    content = f.read()
                lines = content.split('\n')
                self._total_lines = len(lines)
                self._cache[self.filename] = lines
            except FileNotFoundError:
                self._cache[self.filename] = []

    def get_text(self, start, end, focus):
        lines = self._cache.get(self.filename, [])
        text = []
        for i in range(start, end):
            if i < len(lines):
                text.append(lines[i])
            else:
                text.append('')
        return text

    def keys(self, focus):
        return []

    def get_cursor_coords(self, size):
        return (0, 0)

    def set_focus(self, focus):
        pass

    def set_options(self, options):
        pass

    def update_size(self, size):
        pass

class TextEditor(urwid.Pile):
    def __init__(self, filename):
        self.filename = filename
        self.walker = LazyTextWalker(filename)
        self.text_box = urwid.ListBox(self.walker)
        self.footer = urwid.Text("Ctrl+S: Save | Ctrl+Q: Quit | Ctrl+L: New Line | Ctrl+D: Delete Char | Ctrl+B: Backspace | Ctrl+R: Right | Ctrl+L: Left | Ctrl+J: Join Lines | Ctrl+K: Split Line")
        self.footer = urwid.AttrWrap(self.footer, 'footer')
        self.pile = urwid.Pile([self.text_box, self.footer])
        self.loop = urwid.MainLoop(self.pile, unhandled_input=self._on_keypress)
        self.focus_col = 0
        self.focus_row = 0

    def _on_keypress(self, key):
        if key == 'ctrl+s':
            self.save()
        elif key == 'ctrl+q':
            self.quit()
        elif key == 'ctrl+l':
            self.new_line()
        elif key == 'ctrl+d':
            self.delete_char()
        elif key == 'ctrl+b':
            self.backspace()
        elif key == 'ctrl+r':
            self.right()
        elif key == 'ctrl+left':
            self.left()
        elif key == 'ctrl+j':
            self.join_lines()
        elif key == 'ctrl+k':
            self.split_line()

    def save(self):
        lines = self.walker._cache.get(self.filename, [])
        with open(self.filename, 'w') as f:
            f.write('\n'.join(lines))

    def quit(self):
        raise urwid.ExitMainLoop()

    def new_line(self):
        lines = self.walker._cache.get(self.filename, [])
        if self.focus_row < len(lines):
            lines.insert(self.focus_row, '')
            self.walker._cache[self.filename] = lines
            self.text_box.set_focus(self.focus_row)

    def delete_char(self):
        lines = self.walker._cache.get(self.filename, [])
        if self.focus_row < len(lines) and self.focus_col < len(lines[self.focus_row]):
            lines[self.focus_row] = lines[self.focus_row][:self.focus_col] + lines[self.focus_row][self.focus_col+1:]
            self.walker._cache[self.filename] = lines
            self.text_box.set_focus(self.focus_row)

    def backspace(self):
        lines = self.walker._cache.get(self.filename, [])
        if self.focus_row < len(lines) and self.focus_col > 0:
            lines[self.focus_row] = lines[self.focus_row][:self.focus_col-1] + lines[self.focus_row][self.focus_col:]
            self.walker._cache[self.filename] = lines
            self.text_box.set_focus(self.focus_row)
        elif self.focus_row > 0:
            prev_line = lines[self.focus_row-1]
            curr_line = lines[self.focus_row]
            lines[self.focus_row-1] = prev_line + curr_line
            lines[self.focus_row] = ''
            self.walker._cache[self.filename] = lines
            self.text_box.set_focus(self.focus_row-1)

    def right(self):
        lines = self.walker._cache.get(self.filename, [])
        if self.focus_row < len(lines) and self.focus_col < len(lines[self.focus_row]):
            self.focus_col += 1
            self.text_box.set_focus(self.focus_row, self.focus_col)

    def left(self):
        lines = self.walker._cache.get(self.filename, [])
        if self.focus_row < len(lines) and self.focus_col > 0:
            self.focus_col -= 1
            self.text_box.set_focus(self.focus_row, self.focus_col)
        elif self.focus_row > 0:
            self.text_box.set_focus(self.focus_row-1)
            self.focus_col = len(lines[self.focus_row-1])

    def join_lines(self):
        lines = self.walker._cache.get(self.filename, [])
        if self.focus_row < len(lines) - 1:
            lines[self.focus_row] = lines[self.focus_row] + lines[self.focus_row+1]
            del lines[self.focus_row+1]
            self.walker._cache[self.filename] = lines
            self.text_box.set_focus(self.focus_row)

    def split_line(self):
        lines = self.walker._cache.get(self.filename, [])
        if self.focus_row < len(lines) and self.focus_col < len(lines[self.focus_row]):
            lines.insert(self.focus_row+1, lines[self.focus_row][self.focus_col:])
            lines[self.focus_row] = lines[self.focus_row][:self.focus_col]
            self.walker._cache[self.filename] = lines
            self.text_box.set_focus(self.focus_row+1)

def main(filename):
    editor = TextEditor(filename)
    editor.loop.run()

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("Usage: python editor.py <filename>")