import sys
from vispy import app, scene
from vispy.visuals.transforms import MatrixTransform
from vispy.scene import Visual3D
from vispy import geometry
from vispy.util import keys
import numpy as np
import time
import math

# GLSL Shaders
VERTEX_SHADER = """
#version 140
uniform mat4 u_matrix;
uniform float u_time;
uniform float u_life;
uniform float u_gravity;
uniform float u_spread;
uniform float u_color_speed;
attribute vec3 a_position;
attribute vec3 a_velocity;
attribute vec3 a_color;
varying vec3 v_color;
varying float v_life;

void main() {
    vec3 pos = a_position;
    vec3 vel = a_velocity;
    
    // Simple physics simulation
    vel.y -= u_gravity * u_time;
    pos += vel * u_time;
    
    // Fade out
    v_life = u_life - u_time;
    if (v_life < 0.0) v_life = 0.0;
    
    // Color fading
    vec3 final_color = a_color;
    final_color *= (v_life / u_life);
    
    v_color = final_color;
    
    gl_Position = u_matrix * vec4(pos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 140
precision highp float;
varying vec3 v_color;
varying float v_life;

void main() {
    if (v_life <= 0.0) discard;
    
    // Add some glow effect based on life
    float glow = 1.0 - v_life;
    vec3 final_color = v_color * (1.0 + glow * 0.5);
    
    gl_FragColor = vec4(final_color, 1.0);
}
"""

class FireworkVisual(Visual3D):
    def __init__(self, parent=None):
        super(FireworkVisual, self).__init__(parent=parent)
        self._init_buffers()
        self._init_program()
        self._init_data()
        
    def _init_buffers(self):
        self._pos_buffer = None
        self._vel_buffer = None
        self._col_buffer = None
        
    def _init_program(self):
        self._program = scene.programs.Program(
            vertex_shader=VERTEX_SHADER,
            fragment_shader=FRAGMENT_SHADER
        )
        
    def _init_data(self):
        # Initial data for a single particle
        self._particles = []
        
    def set_data(self, positions, velocities, colors, life, gravity, spread, color_speed):
        if len(self._particles) == 0:
            self._init_buffers()
            
        # Create VBOs
        if self._pos_buffer is None:
            self._pos_buffer = geometry.VBO()
            self._vel_buffer = geometry.VBO()
            self._col_buffer = geometry.VBO()
            
        # Prepare data
        pos_data = np.array(positions, dtype=np.float32)
        vel_data = np.array(velocities, dtype=np.float32)
        col_data = np.array(colors, dtype=np.float32)
        
        # Update buffers
        self._pos_buffer.set_data(pos_data)
        self._vel_buffer.set_data(vel_data)
        self._col_buffer.set_data(col_data)
        
        # Set uniforms
        self._program['u_matrix'] = self._transform.matrix
        self._program['u_time'] = 0.0
        self._program['u_life'] = life
        self._program['u_gravity'] = gravity
        self._program['u_spread'] = spread
        self._program['u_color_speed'] = color_speed
        
    def update(self, dt):
        # Update time for animation
        self._program['u_time'] = dt
        
    def _on_resize(self, event):
        self._transform.set_matrix(scene.transforms.IdentityTransform())
        
    def _on_mouse_move(self, event):
        pass
        
    def _on_mouse_press(self, event):
        pass
        
    def _on_mouse_release(self, event):
        pass
        
    def _on_mouse_wheel(self, event):
        pass
        
    def _on_key_press(self, event):
        pass
        
    def _on_key_release(self, event):
        pass
        
    def _on_draw(self, event):
        self._program.draw()

class Canvas(app.Canvas):
    def __init__(self, *args, **kwargs):
        super(Canvas, self).__init__(*args, **kwargs)
        self._init_scene()
        self._init_simulation()
        self._init_timer()
        self._init_interactions()
        
    def _init_scene(self):
        self._visual = FireworkVisual()
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual.set_matrix_transform(self._visual.get_matrix_transform())
        self._visual.set_matrix_transform(MatrixTransform())
        self._visual