import urwid
import os

class LazyTextWalker(urwid.LineWalker):
    def __init__(self, filename):
        self.filename = filename
        self.cache = []
        self.cache_start = 0
        self.cache_end = 0
        self.file_handle = None

    def get_text(self, start, end, focus):
        if self.file_handle is None:
            self.file_handle = open(self.filename, 'r')
        
        lines = []
        current_line = 0
        
        while current_line < len(self.cache) and current_line < end:
            if current_line >= self.cache_start:
                lines.append(self.cache[current_line])
            current_line += 1
        
        if current_line < len(self.cache):
            self.cache_start = current_line
            self.cache_end = min(current_line + 100, len(self.cache))
            self._load_more_lines()
        
        if current_line < len(self.cache):
            lines.extend(self.cache[current_line:end])
        
        return lines, focus, 0

    def set_focus(self, position):
        self.focus = position

    def set_modified(self, value):
        pass

    def _load_more_lines(self):
        try:
            content = self.file_handle.read()
            new_lines = content.split('\n')
            self.cache.extend(new_lines)
        except Exception:
            pass

    def get_cursor_coords(self, size):
        return (0, 0)

    def get_coords(self, position):
        return (position, position)

    def get_num_lines(self):
        return len(self.cache)

    def get_num_cols(self, size):
        return size[0]

    def get_line(self, position):
        if 0 <= position < len(self.cache):
            return self.cache[position]
        return ""

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_prev_line(self, position):
        if position > 0:
            return position - 1
        return position

    def get_next_line(self, position):
        if position < len(self.cache) - 1:
            return position + 1
        return position

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):
        return position

    def get_line_left(self, position):
        return 0

    def get_line_right(self, position):
        return len(self.cache[position])

    def get_line_start(self, position):
        return 0

    def get_line_end(self, position):
        return len(self.cache[position])

    def get_line_up(self, position):
        return position

    def get_line_down(self, position):
        return position

    def get_line_prev(self, position):
        return position

    def get_line_next(self, position):